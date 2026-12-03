"""Canonical Pulse orchestrator -- the single source that assembles a
valuable, statistically-rigorous fairness read from a dataset.

One library function so Pulse (the task consumer) and the Navigator share
*identical* logic; the divergent hand-rolled consumer handler is the root
cause of the recent breakages and is replaced by a thin shim that calls
:func:`run_pulse`.

Pipeline (each stage wrapped -- a partial failure degrades, never raises):

  1. prepare_protected_attributes  (Phase-1 canonical binning: DOB->age,
     identifiers excluded, quantile bins, sibling preference)
  2. data quality                  (build_quality_report / DataBiasValidator)
  3. PER protected variable: FairnessAnalyzer.compute_all_metrics with
     BOOTSTRAP CONFIDENCE INTERVALS (statistical rigor) + group sizes; the
     headline reference-vs-worst selection-rate gap carries a NEWCOMBE
     HYBRID SCORE interval (valid at zero counts and small n) and
     significance = that interval excludes 0, gated by an omnibus test and
     BH-FDR corrected across attributes
  4. bias taxonomy + proxies + intersectional  (BiasDetector.full_audit)
  5. causal overview               (build_causal_skeleton -> direct vs
     indirect/proxy paths, optional DoWhy identifiability)
  6. recommended fairness definition (works without ground truth)
  7. recommended interventions / controls (mapped from detected bias)
  8. per-variable verdict + worst-case roll-up (Kearns subgroup approach)

Result is a JSON-serialisable superset of the legacy contract (legacy keys
kept so the current UI keeps working; new keys: ``perVariable``,
``interventions``, richer ``causal``) -- the frontend redesign consumes the
new keys.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# The library's ONE text normaliser/tokeniser, shared with every lexicon in
# vfairness.llm.scorers. Imported at module scope on purpose: vfairness/
# __init__.py loads `.llm` before `.operations`, so scorers is always already
# initialised by the time this module executes, and a lazy import inside
# _label_quality would be swallowed by its own _safe() wrapper on failure.
# Text values whose meaning needs no declaration, and the two coding helpers,
# live in ``vfairness._favourable`` since G-57 (2026-11-21), so Pulse and the
# bias detector code a decision column by one rule. The names are the ones this
# module and its tests have always used.
from vfairness._favourable import SELF_DESCRIBING_BINARY as _SELF_DESCRIBING_BINARY
from vfairness._favourable import code_decision_column as _code_decision_column
from vfairness._favourable import (  # noqa: F401
    declared_favourable_value as _declared_favourable_value,
)
from vfairness._triage import is_measured
from vfairness.llm.scorers import identifier_tokens

_MIN_GROUP_DEFAULT = 20  # Audit-grade default: 20 keeps small
# protected cells visible while still
# producing usable selection-rate
# estimates (Wilson 95% half-width on a
# p=0.5 cell at n=20 is ±0.22, tight
# enough to flag adverse impact, loose
# enough to read with a low_n_warning).
# The library function default (30, the
# n >= 30 rule of thumb) suits *reporting*; the audit
# context wants small protected cells
# visible by default. Callers can still
# override via inputs.minGroupSize.
_MIN_GROUP = _MIN_GROUP_DEFAULT  # legacy alias; still referenced where the
# CONSTANT is the right anchor (e.g. the
# "minReliable" diagnostics field). For the
# per-run gate, prefer the runtime override
# read from inputs.minGroupSize in run_pulse
# (see _resolve_min_group below).


def _resolve_min_group(inputs: Dict[str, Any]) -> int:
    """Read the per-run min_group_size override from the caller's inputs.

    The library default is 20 (_MIN_GROUP_DEFAULT: the audit-grade
    default that keeps small protected cells visible; the reporting
    minimum of 30 (the n >= 30 rule of thumb) is deliberately NOT the default,
    see the constant's comment). A caller can override per run via
    ``inputs.minGroupSize``
    (camelCase) or ``inputs.min_group_size``. Values are clamped to
    [5, 200] to keep statistical sanity: below 5 the rate estimate is
    dominated by noise; above 200 you'll filter every cell on most real
    datasets and the analysis becomes vacuous. Returns the default if no
    override or the value isn't a positive int.
    """
    v = inputs.get("minGroupSize")
    if v is None:
        v = inputs.get("min_group_size")
    try:
        n = int(v) if v is not None else _MIN_GROUP_DEFAULT
    except (TypeError, ValueError):
        return _MIN_GROUP_DEFAULT
    if n < 5:
        return 5
    if n > 200:
        return 200
    return n


_FOUR_FIFTHS = 0.80
_BOOTSTRAP = 1000  # CI rigor
_CI = 0.95

# G-25 individual-fairness thresholds (documented, never silent):
#   * consistency floor 0.80: the kNN consistency metric convention
#     (Zemel et al. 2013): below 0.8, more than one in five of each
#     individual's nearest neighbours on the NON-protected features
#     receives a different decision, i.e. similar people are treated
#     differently. Severity: critical below 0.60 (a coin-flip-like
#     neighbourhood), warn otherwise.
#   * Theil between-group share ceiling 0.20: when more than 20% of
#     the inequality in who receives the favorable outcome lies BETWEEN
#     protected groups rather than within them, group membership (not
#     individual variation) is a first-order driver of the outcome.
#     Severity: critical above 0.50 (group membership dominates), warn
#     otherwise.
_IF_MIN_ROWS = 100  # below this, kNN agreement is noise
_IF_K = 10  # neighbours per point (standard k)
_IF_SAMPLE_CAP = 2000  # kNN evaluated on a seeded subsample cap
_IF_CONSISTENCY_FLOOR = 0.80
_IF_CONSISTENCY_CRITICAL = 0.60
_IF_BETWEEN_SHARE_CEILING = 0.20
_IF_BETWEEN_SHARE_CRITICAL = 0.50

# G-25 remainder, counterfactual flip threshold (documented):
#   * counterfactual fairness asks for INVARIANCE under a protected-
#     attribute flip on an otherwise identical row (Kusner et al. 2017),
#     and Pulse models are deterministic at scoring time, so ANY nonzero
#     flip rate is direct evidence the decision depends on the protected
#     attribute (warn). Critical at >= 5%: one decision in twenty
#     changing on the protected attribute alone.
_CF_FLIP_CRITICAL = 0.05

# G-38 label-quality knobs (documented):
#   * label base-rate skew reuses the four-fifths band as an EVIDENTIARY
#     screen on the recorded favorable-outcome rate per group (it is not
#     a legal threshold here; labels are not selections). Critical below
#     0.5: the reference group's favorable label is recorded at more
#     than double the rate.
#   * annotator agreement: flagged when the lowest group's inter-
#     annotator agreement sits >= 10 points below the highest group's
#     (labels are less reliable exactly for that group).
_LQ_SKEW_RATIO = 0.8
_LQ_SKEW_CRITICAL = 0.5
_LQ_AGREEMENT_GAP = 0.10
#: Column-name tokens that mark a human labelling pass. Matched as WHOLE
#: identifier tokens (see ``_lq_annotator_columns``), never as substrings.
#:
#: READINESS-6, 2026-09-10. This was ("annotator", "rater", "coder") matched
#: with ``t in str(c).lower()``. MEASURED: a frame carrying ``encoder_output``
#: and ``decoder_state`` selected BOTH of them ("coder" is a substring of
#: en-CODER and de-CODER), passed the ``len(ann_cols) >= 2`` gate, and computed
#: an inter-annotator agreement statistic and Cohen's kappa over two
#: neural-network layer outputs. In the same measurement a genuinely
#: multi-annotated frame using ``judge_1 / judge_2 / reviewer_a / worker_id``
#: selected NOTHING and took the notApplicable branch. Wrong in both
#: directions at once, from one substring test.
_LQ_ANNOTATOR_TOKENS = (
    "annotator",
    "annotation",
    "rater",
    "coder",
    "judge",
    "reviewer",
    "labeler",
    "labeller",
    "labelers",
    "grader",
    "assessor",
    "worker",
    "turker",
)

#: A label column carries a small set of repeated labels. Above this many
#: distinct values it is an identifier or free text, not something two people
#: can agree on: ``worker_id`` passes the NAME test and must still be refused.
_LQ_MAX_LABEL_CARDINALITY = 20

# G-44: ethical-stance tags per metric (T1-11). Every fairness metric
# embeds a moral worldview (Friedler, Scheidegger & Venkatasubramanian
# 2016/2021): WAE ("we're all equal") metrics require equal outcome
# rates and treat label differences as structural bias; WYSIWYG ("what
# you see is what you get") metrics trust the recorded labels as ground
# truth and require equal treatment CONDITIONAL on them. Neither is
# "correct"; picking one is a values decision, which is why the tag is
# surfaced instead of silently choosing. Explicit per-name entries only
# (the exact keys FairnessAnalyzer.compute_all_metrics emits); an
# unmapped metric carries no tag rather than a guessed one.
_METRIC_STANCE: Dict[str, Dict[str, str]] = {
    "demographic_parity_difference": {
        "basis": "group",
        "worldview": "WAE",
        "note": (
            "Requires equal favorable-outcome rates across groups, "
            "regardless of the recorded labels: differences in the "
            "labels are treated as structural bias to correct."
        ),
    },
    "demographic_parity_ratio": {
        "basis": "group",
        "worldview": "WAE",
        "note": (
            "The ratio form of demographic parity (the four-fifths "
            "screen reads this): equal outcome rates regardless of "
            "recorded labels."
        ),
    },
    "equalized_odds_difference": {
        "basis": "group",
        "worldview": "WYSIWYG",
        "note": (
            "Trusts the recorded outcomes as ground truth and "
            "requires equal error rates conditional on them; "
            "inherits any bias in how the labels were made."
        ),
    },
    "equal_opportunity_difference": {
        "basis": "group",
        "worldview": "WYSIWYG",
        "note": (
            "Equal true-positive rates among the label-qualified; "
            "trusts the labels to say who is qualified."
        ),
    },
    "predictive_parity_difference": {
        "basis": "group",
        "worldview": "WYSIWYG",
        "note": ("Equal precision conditional on the recorded outcome; trusts the labels."),
    },
    "mae_parity_difference": {
        "basis": "group",
        "worldview": "WYSIWYG",
        "note": ("Equal mean absolute error against recorded values; trusts the recorded values."),
    },
    "rmse_parity_difference": {
        "basis": "group",
        "worldview": "WYSIWYG",
        "note": (
            "Equal root-mean-square error against recorded values; trusts the recorded values."
        ),
    },
}

# G-35 cohort-error-analysis knobs (documented):
#   * cohorts are level-crossings of feature PAIRS (Azure error-tree
#     style, depth 2), categorical features with <= 8 levels only;
#   * a cohort needs n >= 30 to be read (below that the error rate is
#     sampling noise);
#   * the retained evaluation set is capped at the 50 worst cohorts;
#   * a finding fires when the worst cohort's error rate is at least
#     DOUBLE the baseline error rate (lift >= 2; critical at >= 3).
_COHORT_MIN_N = 30
_COHORT_MAX_LEVELS = 8
_COHORT_MAX_FEATURES = 12  # lowest-cardinality features enter pairs
_COHORT_MAX_COHORTS = 50
_COHORT_LIFT_WARN = 2.0
_COHORT_LIFT_CRITICAL = 3.0
# Column names of the decisions and labels in the frame handed to the library's
# subgroup scan (G-01); chosen so they cannot collide with a user column.
_COHORT_TRUTH = "__pulse_cohort_label__"
_COHORT_PRED = "__pulse_cohort_decision__"
# G-02: the split-confirmed subgroup scans beside the cohort table. Rules are
# found on one half of the rows (seeded, stratified by decision and protected
# attributes) and the top _SUBGROUP_TOP_K are tested once on the other half,
# with Benjamini-Yekutieli across them. The selection-rate scan reads the
# decisions, so it runs with or without ground truth.
_SUBGROUP_TOP_K = 10
_SUBGROUP_MAX_DEPTH = 3
_SUBGROUP_SEED = 0
_SUBGROUP_ALPHA = 0.05


def _subgroup_view(scan: Dict[str, Any]) -> Dict[str, Any]:
    """A library subgroup scan (G-01, G-02) in Pulse's camelCase shape."""
    if scan.get("status") != "measured":
        return {"available": False, "reason": str(scan.get("reason") or "not measured")}

    def row(s: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "rule": s["rule"],
            "predicates": s["predicates"],
            "depth": s["depth"],
            "role": s["role"],
            "stage": s["stage"],
            "n": s["n"],
            "rate": s["rate"],
            "restRate": s["rate_rest"],
            "difference": s["difference"],
            "differenceCi": s["difference_ci"],
            "ratio": s["ratio"],
            "pValue": s["pvalue"],
            "adjustedPValue": s["adjusted_pvalue"],
            "estimatedOn": s["estimated_on"],
            "searchRate": (s.get("search") or {}).get("rate"),
            "protectedColumns": s["protected_columns"],
        }

    conf = scan.get("confirmation") or {}
    subs = scan.get("subgroups") or []
    return {
        "available": True,
        "rate": scan["rate"],
        "harmDirection": scan["harm_direction"],
        "column": scan["column"],
        "directionBasis": scan.get("direction_basis"),
        "maxDepth": scan["max_depth"],
        "minSupport": scan["min_support"],
        "featuresUsed": scan.get("features_used") or [],
        "featuresSkipped": scan.get("features_skipped") or [],
        "numericBands": scan.get("numeric_bands") or {},
        "slicesSearched": (scan.get("search") or {}).get("n_slices_evaluated"),
        "searchTruncated": bool((scan.get("search") or {}).get("truncated")),
        "test": conf.get("test"),
        "correction": conf.get("correction"),
        "familySize": conf.get("family_size"),
        "split": conf.get("split"),
        "confirmed": [row(s) for s in subs if s["stage"] == "confirmed"],
        "notConfirmed": [row(s) for s in subs if s["stage"] == "not_confirmed"],
        "statement": scan.get("statement"),
    }


# G-42 trimmed-mean robustness: when dropping each group's extreme 5% of
# scores (2.5% per tail) moves the selection-rate gap by more than 20%
# relative, the headline gap partially rides on extreme-score rows
# (data-entry outliers or a thin tail) and the row gets a robustnessNote.
_TRIM_TAIL = 0.025
_TRIM_DIVERGENCE = 0.20
#: A relative change needs a baseline. Below this absolute selection-rate gap,
#: a "the gap moved by more than 20 percent" note is a ratio of nearly nothing
#: against nearly nothing, so no note is emitted. READINESS-6, 2026-09-10.
_TRIM_MIN_BASELINE = 0.005


def _safe(fn, default, *, degraded=None, label=None):
    """Run `fn`; on ANY exception return `default` so a section never
    crashes Pulse. When `degraded` (a list) is supplied, a swallowed
    failure is RECORDED -- a silently-substituted default must never be
    indistinguishable from a real clean result. The caller folds recorded
    degradations into the verdict so a collapsed load-bearing stage can
    never read as a pass.
    """
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 -- a section must never crash Pulse
        if degraded is not None:
            degraded.append(
                {
                    "stage": str(label or getattr(fn, "__name__", "section")),
                    "error": f"{type(e).__name__}: {e}"[:300],
                }
            )
        return default


def _assurance_scope_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The G-59 declarations a Pulse run may carry, for the verdict's assuranceScope.

    ``data_provenance`` (type historical, pooled, test or synthetic, with source
    and collection period), ``assessor``, ``independence`` and ``access`` /
    ``access_profile``, in snake or camel case. Anything that is not a mapping
    is left out, so the scope records it as not declared rather than guessing.
    """
    out: Dict[str, Any] = {}
    for kwarg, keys in (
        ("data_provenance", ("data_provenance", "dataProvenance")),
        ("assessor", ("assessor",)),
        ("independence", ("independence", "independence_declaration")),
        ("access", ("access", "access_profile", "accessProfile")),
    ):
        for key in keys:
            value = inputs.get(key) if isinstance(inputs, dict) else None
            if isinstance(value, dict) and value:
                out[kwarg] = value
                break
    return out


def _opinion_no_better_than_verdict(assurance: Any, per_variable: List[Dict[str, Any]]) -> None:
    """Hold the assurance opinion to the verdict it qualifies, in place.

    With no protected variable assessable the headline says "Could not compute
    a reliable fairness verdict on this data", and the opinion engine still
    issued "Qualified" (deployable with remediations) whenever another stage
    raised a material finding, such as a proxy read on 16 rows (follow-up,
    2026-11-29). An opinion cannot be better than the verdict it qualifies, so
    Unqualified and Qualified become a Disclaimer and the findings stay listed.
    An Adverse opinion is kept: it is not better than "could not compute", and
    a material defect found elsewhere still blocks.
    """
    if not isinstance(assurance, dict) or any(v.get("assessable") for v in per_variable):
        return
    if str(assurance.get("overall") or "") not in ("Unqualified", "Qualified"):
        return
    before = str(assurance.get("oneLineVerdict") or "")
    limitation = (
        before[before.find(" Scope limitation:") :] if " Scope limitation:" in before else ""
    )
    assurance["overall"] = "Disclaimer"
    assurance["blocksDeployment"] = False
    assurance["oneLineVerdict"] = (
        "No fairness opinion: no protected variable had enough grouped data to assess, "
        "so the fairness verdict could not be computed and an opinion cannot be better "
        "than that. The findings below are listed for review, not as a basis for "
        "deployment." + limitation
    )


def _jsonify(o: Any) -> Any:
    """Recursively coerce numpy scalars/arrays to plain JSON types.

    FairnessAnalyzer / pandas leak np.bool_ / np.float64 which Deno's JSON
    and Python's json both reject. The result MUST be serialisable end to
    end (consumer -> submit-result -> browser), so sanitise once at the top.
    """
    if isinstance(o, dict):
        return {str(k): _jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonify(v) for v in o]
    if isinstance(o, np.generic):
        v = o.item()
        # NaN AND +/-Infinity -> None. Non-finite floats (e.g. an inf
        # disparity ratio when a reference group's selection rate is 0)
        # serialise as `NaN`/`Infinity` tokens that strict JSON parsers
        # (the browser, the consumer transport) reject -- "Out of range
        # float values are not JSON compliant". Coerce once, here.
        return None if isinstance(v, float) and not math.isfinite(v) else v
    if isinstance(o, float):
        return None if not math.isfinite(o) else o  # NaN/Inf -> None
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    # pandas / numpy containers can leak from library calls. This runs
    # OUTSIDE _safe, so an un-handled object here fails the WHOLE Pulse
    # (the consumer JSON-encodes the result). Coerce defensively; never let
    # the result be unserialisable.
    if isinstance(o, pd.DataFrame):
        return _jsonify(o.reset_index().to_dict(orient="records"))
    if isinstance(o, pd.Series):
        return _jsonify({str(k): v for k, v in o.to_dict().items()})
    if isinstance(o, (pd.Index, np.ndarray)):
        return _jsonify(list(o))
    if hasattr(o, "to_dict"):
        try:
            return _jsonify(o.to_dict())
        except Exception:  # noqa: BLE001
            return str(o)
    import dataclasses

    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return _jsonify(dataclasses.asdict(o))
    if hasattr(o, "__dict__"):
        return _jsonify(vars(o))
    return str(o)


def _coerce_binary(s: pd.Series) -> np.ndarray:
    """Length-preserving 0/1 coercion.

    MUST NOT drop rows -- the result is index-aligned with the group /
    sensitive columns elsewhere. Null-prediction rows are removed once,
    up-front, in run_pulse so every array stays the same length and the
    same rows. (A previous dropna() here silently misaligned groups.)
    """
    if s.dtype == bool:
        return s.astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(s):
        num = pd.to_numeric(s, errors="coerce")
        u = set(pd.unique(num.dropna()))
        if u and u <= {0, 1}:
            return num.fillna(0).astype(int).to_numpy()
        if u and len(u) <= 2:
            # A two-valued code (1/2, -1/1) is coded from its declared
            # favourable value before it gets here (_code_decision_column);
            # split at its median, a minority higher code read every row as
            # favourable. Refused rather than guessed.
            raise ValueError(
                f"numeric column '{s.name}' holds the codes {sorted(u)}; it must be coded "
                "from a declared favourable value (inputs.decision_labels."
                "favourable_values), never split at its median"
            )
        thr = float(np.nanmedian(num)) if num.notna().any() else 0.5
        return (num.fillna(thr - 1) >= thr).astype(int).to_numpy()
    # TEXT IS NEVER GUESSED (2026-10-09). This used to code a fixed list of
    # "truthy" words as 1 and everything else as 0, so an "Invited"/"Rejected"
    # column read as nobody invited at all. run_pulse now codes a text decision
    # or label column from its declared favourable value before anything reads
    # it (_code_decision_column), so text only reaches this point when the
    # values carry their own meaning (0/1 or true/false), or when a caller
    # skipped the declaration, which is refused rather than guessed.
    low = s.astype("string").str.strip().str.lower()
    seen = set(low.dropna().unique())
    for zero, one in _SELF_DESCRIBING_BINARY:
        if seen and seen <= {zero, one}:
            return (low == one).fillna(False).astype(int).to_numpy()
    raise ValueError(
        f"text column '{s.name}' holds {sorted(seen)[:8]}; it must be coded from a "
        "declared favourable value (inputs.decision_labels.favourable_values), "
        "never guessed"
    )


#: G-20: the ``method`` of an adjustedDisparity row. Each per-mediator gap is
#: the within-stratum rate difference weighted by stratum size, and the row
#: keeps the smallest of them. It is not Mantel-Haenszel weighting.
_ADJUSTED_DISPARITY_METHOD = "stratum_size_weighted_min_gap"
#: The ``method`` of a confoundedBy entry (one mediator's size-weighted gap).
_CONFOUND_GAP_METHOD = "stratum_size_weighted_gap"
_ADJUSTED_DISPARITY_METHOD_NOTE = (
    "The adjusted gap is a size-weighted within-stratum gap: within each "
    "stratum of another protected attribute, the gap in rates between the "
    "best and the worst group, averaged with stratum sizes as weights, and "
    "the smallest of these over the attributes scanned. It carries no test "
    "and no interval. 'material' means it is at least 5 points either way; it "
    "is not statistical significance. The Mantel-Haenszel reading beside it "
    "carries the intervals and the tests."
)
#: G-20a: the ``method`` of a row added only because the stratified reading
#: shows a reversal or a gap the pooled data hide.
_REVERSAL_ONLY_METHOD = "mantel_haenszel_risk_difference"
_REVERSAL_ONLY_METHOD_NOTE = (
    "The pooled data show no adverse gap on this attribute, but within the strata "
    "of another protected attribute the Mantel-Haenszel reading shows one (or a "
    "reversal), with the CMH test corrected across the stratifiers read. The "
    "adjusted gap here is the Mantel-Haenszel risk difference, with its interval."
)


def _pick(df: pd.DataFrame, names) -> Optional[str]:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    for c in df.columns:
        cl = c.lower()
        if any(cl == n or cl.endswith("_" + n) or cl.startswith(n + "_") for n in names):
            return c
    return None


#: Exact column names read as the model's continuous score.
_SCORE_NAMES = ("probability", "proba", "prob", "score", "y_score", "y_prob", "confidence")


def _model_score_column(
    df: pd.DataFrame,
    model_output: List[str],
    declared: Optional[str],
    pred_col: Optional[str],
    label_col: Optional[str],
) -> Dict[str, Any]:
    """The column read as the model's continuous score, or why none is.

    FOLLOW-UPS 5, 2026-11-29. Seven stages (the Pareto sweep, route B
    multiplicity, calibration, the label-choice test, the mitigation sweep,
    the trimmed-gap note and the LL144 scoring rate) each called ``_pick``
    with these names, and ``_pick`` takes the first column that merely ends in
    "_score": on the recruitment data that was ``skill_match_score``, a
    feature, ahead of ``model_score``. The score is now one decision for the
    whole run: the declared ``score_column`` when given; otherwise the one
    continuous column that the column roles name model output (other than the
    decision and the label) or that is named exactly as one of
    ``_SCORE_NAMES``. Two or more such columns, or none, and no score is read;
    the reason says which, and the stages that need a score say so.

    Returns ``{"column", "source", "candidates", "reason"}`` with ``source``
    ``declared``, ``model_output_role`` or ``name`` and ``reason`` None when a
    column was chosen.
    """
    out: Dict[str, Any] = {"column": None, "source": None, "candidates": [], "reason": None}
    if declared:
        out["source"] = "declared"
        if declared in df.columns:
            out.update({"column": declared, "candidates": [declared]})
        else:
            out["reason"] = (
                f'The declared score column "{declared}" is not a column of the upload, '
                "so no score was read."
            )
        return out

    def _continuous(c: Any) -> bool:
        s = pd.to_numeric(df[c], errors="coerce")
        return bool(s.notna().mean() >= 0.5 and s.nunique() >= 5)

    lower = {str(c).lower(): c for c in df.columns}
    roles = [c for c in model_output if c in df.columns]
    named = [lower[n] for n in _SCORE_NAMES if n in lower]
    cands: List[Any] = []
    for c in roles + named:
        if c in (pred_col, label_col) or c in cands:
            continue
        if _continuous(c):
            cands.append(c)
    out["candidates"] = [str(c) for c in cands]
    if len(cands) == 1:
        out["column"] = cands[0]
        out["source"] = "model_output_role" if cands[0] in roles else "name"
        return out
    if cands:
        out["reason"] = (
            "Several columns could be the model's score ("
            + ", ".join(f'"{c}"' for c in cands)
            + "), so none was read: declare the one the model produced as score_column."
        )
        return out
    look_alike = [
        str(c)
        for c in df.columns
        if c not in (pred_col, label_col)
        and any(
            str(c).lower().endswith("_" + n) or str(c).lower().startswith(n + "_")
            for n in _SCORE_NAMES
        )
    ]
    out["reason"] = (
        "No column was declared as the model's score (score_column), and none is "
        "recognised as one (a model-output column, or one named "
        + ", ".join(_SCORE_NAMES)
        + ", holding a continuous number)."
        + (
            " "
            + ", ".join(f'"{c}"' for c in look_alike)
            + " "
            + ("is" if len(look_alike) == 1 else "are")
            + " named like a score but not read as the model's output without a "
            "declaration: such a name is as often a feature."
            if look_alike
            else ""
        )
    )
    return out


def _tone(gap: float) -> str:
    return "critical" if gap >= 0.20 else "warn" if gap >= 0.10 else "pass"


# Canonical tone ranks. The library emits several severity vocabularies
# (warn/critical here; low/medium/high/severe/info from the bias detector;
# high from the proxy outcome screen). They MUST all map to a rank, and an
# UNRECOGNISED token must never silently rank 0 ("pass") -- that
# downgraded real high/medium/severe findings to pass inside _worst_tone.
_TONE_RANK = {
    "pass": 0,
    "ok": 0,
    "none": 0,
    "info": 0,
    "warn": 1,
    "low": 1,
    "medium": 1,
    "moderate": 1,
    "watch": 1,
    "review": 1,
    "critical": 2,
    "high": 2,
    "severe": 2,
    "strong": 2,
    "significant": 2,
}


def _design_reading(
    frame: pd.DataFrame,
    y_pred: np.ndarray,
    row: Dict[str, Any],
    weight_column: Optional[str],
    cluster_column: Optional[str],
) -> Dict[str, Any]:
    """A per-variable row's pair read under a declared sampling design (G-06).

    The same worst and reference groups, with Hajek rates, each group's Kish
    and design-effective sizes and the gap's interval from the cluster-robust
    linearised variance. Context beside the row: the row's own interval, its
    tone and the verdict stay row-based.
    """
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
    )

    attr = row["attribute"]
    for c in (weight_column, cluster_column):
        if c is not None and c not in frame.columns:
            return {"available": False, "reason": f"{c!r} is not a column of the data"}
    y = np.asarray(y_pred, dtype=float)
    if not np.isin(y[np.isfinite(y)], (0.0, 1.0)).all():
        return {"available": False, "reason": "the decisions are not 0/1"}
    g = frame[attr].astype("string").fillna("missing").to_numpy()[: len(y)]
    pair = [str(row["referenceGroup"]), str(row["worstGroup"])]
    keep = np.isin(g, pair)
    w = None
    if weight_column is not None:
        w = pd.to_numeric(frame[weight_column], errors="coerce").to_numpy(dtype=float)[: len(y)]
        if np.any(np.isfinite(w) & (w < 0)):
            return {"available": False, "reason": "a weight is negative"}
    y_use = np.where(keep, y, np.nan)
    est = design_group_rates(
        y_use,
        np.where(keep, g, None),
        weights=w,
        clusters=None if cluster_column is None else frame[cluster_column].iloc[: len(y)],
        confidence_level=_CI,
    )
    if not all(p_ in est["groups"] for p_ in pair):
        return {"available": False, "reason": "a group of the pair keeps no weighted row"}
    d = design_difference(est, pair[1], pair[0])
    return {
        "available": True,
        "weightColumn": weight_column,
        "clusterColumn": cluster_column,
        "nClusters": est["n_clusters"],
        "referenceGroup": pair[0],
        "worstGroup": pair[1],
        "gap": -d["value"],
        "ciLow": None if d["ci"] is None else -d["ci"][1],
        "ciHigh": None if d["ci"] is None else -d["ci"][0],
        "pValue": d["pvalue"],
        "ciLevel": _CI,
        "groups": [
            {
                "group": p_,
                "n": est["groups"][p_]["n"],
                "rate": est["groups"][p_]["rate"],
                "nEffective": est["groups"][p_]["n_effective"],
                "nEffectiveDesign": est["groups"][p_]["n_effective_design"],
                "designEffect": est["groups"][p_]["design_effect"],
            }
            for p_ in pair
        ],
        "method": est["method"],
        "plain": (
            "The same pair read with the declared weights and clusters. The row's own "
            "interval, its tone and the verdict are read without them."
        ),
    }


def _ranked_with_ties(ranked: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The verdict's display list with tie groups (G-51), and what they mean.

    Rows come in gap order. Rows whose gap intervals (the ``ciLow``/``ciHigh``
    each row already carries) overlap are chained into one tie group, so the
    display can present them as equal instead of first and second. A row
    without an interval cannot be placed and gets ``tieGroup`` None. Nothing
    is resampled and no other number changes.
    """
    out = [
        {
            "attribute": v["attribute"],
            "worstGroup": v["worstGroup"],
            "gap": v["gap"],
            "tone": v["tone"],
            "significant": v["significant"],
        }
        for v in ranked
    ]
    with_ci = [
        i
        for i, v in enumerate(ranked)
        if isinstance(v.get("ciLow"), (int, float)) and isinstance(v.get("ciHigh"), (int, float))
    ]
    group_of: Dict[int, int] = {}
    # Connected components of interval overlap: sweep by lower bound.
    comps: List[List[int]] = []
    high = float("-inf")
    for i in sorted(with_ci, key=lambda i: float(ranked[i]["ciLow"])):
        lo, hi = float(ranked[i]["ciLow"]), float(ranked[i]["ciHigh"])
        if comps and lo <= high:
            comps[-1].append(i)
            high = max(high, hi)
        else:
            comps.append([i])
            high = hi
    for gid, comp in enumerate(sorted(comps, key=lambda c: min(c)), start=1):
        for i in comp:
            group_of[i] = gid
    for i, row in enumerate(out):
        row["tieGroup"] = group_of.get(i)
    note = {
        "method": "overlap of each row's gap interval, chained in gap order (G-51)",
        "level": _CI,
        "groups": len(comps),
        "notPlaced": [ranked[i]["attribute"] for i in range(len(ranked)) if i not in group_of],
        "plain": (
            "Rows in one tie group are not separated by their intervals and are shown as equal, "
            "not as first and second. Separate groups are ordered by their gaps; overlapping "
            "intervals are a conservative reading, not a test that the gaps are equal."
        ),
    }
    return out, note


def _tone_rank(t: str) -> int:
    """Rank a tone/severity token. Unknown -> 1 (warn), never 0 (pass):
    an unrecognised severity is, by definition, still a flagged finding."""
    return _TONE_RANK.get(str(t).strip().lower().split(".")[-1], 1)


def _worst_tone(*tones: str) -> str:
    """The most severe of several tones (audit-honest: never downgrade).
    Collapses any non-canonical token to the nearest canonical tone."""
    rank = max((_tone_rank(t) for t in tones), default=0)
    return {0: "pass", 1: "warn", 2: "critical"}[rank]


def _cap_unconfirmed(tone: str, significant: bool) -> str:
    """An unconfirmed disparity is at most a watch item ("warn").

    29 CFR 1607.4(D): "Greater differences in selection rate may not constitute
    adverse impact where the differences are based on small numbers and are not
    statistically significant." Applied in every framework, so neither a large
    gap nor a low four-fifths ratio can make a result critical on its own. The
    single-attribute path needs this because _fdr_correct (which applies the
    same cap) does not run when fewer than two attributes are assessable."""
    return "warn" if (not significant and tone == "critical") else tone


def _legal_screen_framework(domain: str, jurisdiction: str) -> Dict[str, Any]:
    """Return the disparity-severity framework that applies to a Pulse
    run given its (domain, jurisdiction) inputs.

    G-46 (2026-11-22): the jurisdiction is resolved to one of the library's
    adverse-impact rule packs (``preprocessing.bias_detection.adverse_impact``),
    the same packs the scan handler's screen reads, so the two cannot diverge.
    An EMPTY jurisdiction resolves to ``unspecified``; it used to be read as
    the United States, so a run that declared nothing was graded under the
    EEOC four-fifths rule as US employment law.

    ``mode`` controls whether the ratio thresholds alone trigger severity
    (``ratio_drives_severity``, the US employment pack) or are gated on
    statistical confirmation (``ratio_is_heuristic``, every other pack).
    ``framework`` names the basis with a citation, and ``pack`` names the rule
    pack, so an auditor can point at WHICH rule was applied.

    Returns
    -------
    dict with keys ``framework, ratio_warn, ratio_critical, mode, pack,
    pack_basis, citations``.
    """
    from vfairness.preprocessing.bias_detection.adverse_impact import (
        _load_rule_pack,
        _names_any,
        is_employment_domain,
        resolve_rule_pack,
    )

    dl = (domain or "").strip().lower()
    resolved = resolve_rule_pack(jurisdiction, domain)
    name = resolved["pack"]
    pack = _load_rule_pack(name)
    matched = str(resolved.get("matched") or "")
    us_matched = bool(resolved.get("us")) and bool(matched)

    # Whole words, the rule that picks the rule pack (follow-ups 3,
    # 2026-11-29). These were stems matched anywhere, and the label they pick
    # names a law: "rent" in "parent portal" and "current accounts" and "hous"
    # in "warehouse robotics" named the Fair Housing Act, "screen" in
    # "candidate screening" Civil Rights Act section 1557, "univers" in
    # "universal basic income" Title VI, and "lend" in "calendar" and
    # "credit" in "accredited" ECOA Regulation B. "screen" is left out:
    # screening is not a health word (candidates, tenants and payments are
    # screened too).
    LENDING = (
        "lend",
        "lends",
        "lending",
        "lender",
        "lenders",
        "credit",
        "credits",
        "creditor",
        "creditors",
        "creditworthiness",
        "loan",
        "loans",
        "mortgage",
        "mortgages",
        "underwrite",
        "underwrites",
        "underwriting",
        "underwriter",
        "underwriters",
        "fintech",
        "bnpl",
    )
    HOUSING = (
        "house",
        "houses",
        "housing",
        "rent",
        "rents",
        "rental",
        "rentals",
        "renter",
        "renters",
        "renting",
        "tenant",
        "tenants",
        "tenancy",
        "lease",
        "leases",
        "leasing",
    )
    HEALTH = (
        "health",
        "healthcare",
        "medic",
        "medics",
        "medical",
        "medicine",
        "medicines",
        "medication",
        "medications",
        "medicaid",
        "medicare",
        "clinic",
        "clinics",
        "clinical",
        "clinician",
        "clinicians",
        "patient",
        "patients",
        "hospital",
        "hospitals",
        "diagnosis",
        "diagnoses",
        "diagnostic",
        "diagnostics",
        "triage",
    )
    EDUCATION = (
        "education",
        "educational",
        "educator",
        "educators",
        "admission",
        "admissions",
        "school",
        "schools",
        "schooling",
        "university",
        "universities",
        "college",
        "colleges",
        "scholarship",
        "scholarships",
        "scholar",
        "scholars",
    )
    INSURANCE = (
        "insurance",
        "reinsurance",
        "insurer",
        "insurers",
        "insured",
        "actuarial",
        "actuary",
        "actuaries",
        "underwriting risk",
    )

    def _domain_label(us: bool) -> Optional[str]:
        if _names_any(dl, LENDING):
            return (
                "ECOA Reg B disparate-impact testing (US lending)"
                if us
                else "EU Consumer Credit Directive disparate-impact testing (lending)"
            ) + ": ratio shown; severity driven by statistical tests + effect size"
        for keys, us_label, eu_label in (
            (HOUSING, "Fair Housing Act", "EU housing-discrimination law"),
            (HEALTH, "Civil Rights Act §1557 (HHS)", "EU patient-rights directives"),
            (EDUCATION, "Title VI", "EU non-discrimination in education"),
            (INSURANCE, "ACA / state insurance commissioners", "EU IDD"),
        ):
            if _names_any(dl, keys):
                return (
                    f"{us_label if us else eu_label}: statistical disparate-impact analysis; "
                    "ratio shown alongside stats"
                )
        return None

    if name == "us_employment":
        label = "EEOC Uniform Guidelines, 4/5ths rule (US, employment, 29 CFR §1607.4(D))"
    elif name == "nyc_ll144":
        label = (
            "NYC Local Law 144 (automated employment decision tools): impact ratios are "
            "published with no pass mark; the 0.80 ratio is shown as a heuristic"
        )
    elif name == "ch":
        label = (
            "Switzerland: no fixed disparity threshold; the ratio is shown alongside "
            "statistical tests and read in context (a pay gap goes to the equal-pay method)"
        )
    elif name == "eu_uk":
        # The library's whole-word employment test, the one that picks the
        # rule pack, so the label cannot call "credit determination" employment.
        if is_employment_domain(domain):
            label = (
                "EU Equality Directives / UK Equality Act 2010 "
                "(employment) - ratio is informational; legal "
                "trigger is statistical disparate-impact testing"
            )
        else:
            label = _domain_label(False) or (
                "EU Equality Directives / UK Equality Act 2010: ratio is informational; "
                "indirect discrimination is read in context"
            )
    elif us_matched and _domain_label(True):
        label = str(_domain_label(True))
    else:
        label = (
            f"Generic adverse-impact heuristic "
            f"(domain={domain or 'unspecified'}, "
            f"jurisdiction={jurisdiction or 'unspecified'}); "
            "no specific framework matched, so the ratio is shown alongside "
            "statistical tests"
        )
    return {
        "framework": label,
        "ratio_warn": 0.80,
        "ratio_critical": 0.50,
        "mode": pack.get("tone_mode") or "ratio_is_heuristic",
        "pack": name,
        "pack_basis": resolved["basis"],
        "citations": list(pack.get("citations") or []),
    }


def _disparity_tone(
    four_fifths: float,
    significant: bool,
    worst_rate: float,
    best_rate: float,
    framework: Optional[Dict[str, Any]] = None,
    effect_size_h: Optional[float] = None,
) -> str:
    """Universal disparity-severity rule, framework-aware.

    Delegates to the library's ``adverse_impact_tone`` (G-46), the rule the
    adverse-impact screen and its rule packs share: exclusion (a zero worst
    rate beside a non-zero best rate) is critical everywhere; under
    ``ratio_drives_severity`` the ratio alone sets the tier; otherwise the
    ratio needs statistical confirmation or an effect size of Cohen's h 0.2
    (0.5 for critical).
    """
    from vfairness.preprocessing.bias_detection.adverse_impact import adverse_impact_tone

    return adverse_impact_tone(
        four_fifths, significant, worst_rate, best_rate, framework, effect_size_h
    )


# Backwards-compat alias: older call sites and any external integrations
# importing _ff_tone keep working with the legacy signature, but now they
# resolve through the universal helper with the generic-heuristic mode.
def _ff_tone(four_fifths: float, significant: bool, worst_rate: float, best_rate: float) -> str:
    return _disparity_tone(four_fifths, significant, worst_rate, best_rate)


def _as_mapping(o: Any) -> Dict[str, Any]:
    """Coerce a dict / dataclass / plain object to a plain dict so the
    snake/camel pickers work. intersectional_disparity_analysis returns
    GroupAdvantage *dataclass instances* (not dicts) when called in-process;
    the Navigator only ever saw dicts because its dispatch JSON-serialises
    first. Pulse calls the engine directly, so coerce here."""
    if isinstance(o, dict):
        return o
    import dataclasses

    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    return dict(getattr(o, "__dict__", {}) or {})


def _scalar(v: Any) -> Any:
    """Enums (e.g. Severity.HIGH) -> their bare name; pass others through."""
    if v is None or isinstance(v, (str, int, float, bool, list, dict)):
        return v
    name = getattr(v, "name", None) or getattr(v, "value", None)
    return str(name if name is not None else v).split(".")[-1].lower()


def _norm_int_group(g: Any) -> Optional[Dict[str, Any]]:
    """Snake/camel-tolerant -> Pulse camelCase intersectional group."""
    if g is None:
        return None
    g = _as_mapping(g)
    if not g:
        return None

    def pick(*k):
        return next((g[x] for x in k if x in g and g[x] is not None), None)

    # The two relative rates are THREE-STATE, and `pick(...) or 1.0` collapsed
    # them to two. `pick` already answers None for absent-or-None, so the
    # `or 1.0` added nothing for the missing case and instead fired
    # ADDITIONALLY on a MEASURED 0.0. On this scale 0.0 and 1.0 are opposite
    # ends: relative_to_best == 0.0 means the group received zero positive
    # outcomes (total exclusion, the strongest disparate-impact reading there
    # is, which is why intersectional.py tracks zero_selection_alerts), while
    # 1.0 means exact parity with the best group. The single worst measurement
    # was reported as the single best.
    #
    # A genuinely MISSING ratio stays None rather than becoming 1.0, because
    # emitting parity for "we did not measure this" is the same defect in a
    # quieter form. The consumer renders could-not-check from None.
    #
    # BGL-S2c (2026-09-17). The test below read `if value is None`, and that is
    # the WRONG half of the third state for this producer: intersectional.py
    # sets these two ratios to float("nan"), not None, whenever their
    # denominator is empty (overall or best selection rate of 0). So the
    # could-not-check warning never fired, and the row went out carrying a bare
    # NaN, which json.dumps(..., allow_nan=False) refuses outright. Measured at
    # the engine boundary (120 rows, nobody selected, so overall_rate is 0.0):
    #
    #   relativeToOverall: nan, relativeToBest: nan, warnings: []
    #   json.dumps(out, allow_nan=False) -> ValueError
    #
    # `is_measured` answers False for None, NaN and the infinities alike, which
    # is the whole question being asked here. The emitted value is None, the
    # JSON null the consumer already renders as could-not-check.
    rel_overall = pick("relative_to_overall", "relativeToOverall")
    rel_best = pick("relative_to_best", "relativeToBest")
    unreported = [
        field
        for field, value in (
            ("relativeToOverall", rel_overall),
            ("relativeToBest", rel_best),
        )
        if not is_measured(value)
    ]
    if not is_measured(rel_overall):
        rel_overall = None
    if not is_measured(rel_best):
        rel_best = None
    group_label = _scalar(pick("group", "label", "name")) or ""

    # The engine's own per-cell reasons (GroupAdvantage.unmeasured), carried
    # across the boundary so the null below is never a bare blank: the reader
    # gets the field name AND why it has no number. Keys are re-cased to match
    # the camelCase fields they describe in this row, so one absent figure is
    # named once rather than twice under two spellings.
    def _camel(name: str) -> str:
        head, *rest = str(name).split("_")
        return head + "".join(part.title() for part in rest)

    cell_unmeasured = {_camel(k): v for k, v in (pick("unmeasured") or {}).items()}
    if unreported:
        warnings.warn(
            f"Intersectional group {group_label!r} reported no measured "
            f"{' and no measured '.join(unreported)}; emitted as None (not "
            "measured) rather than 1.0, which would have claimed parity.",
            UserWarning,
            stacklevel=2,
        )
        for field in unreported:
            cell_unmeasured.setdefault(
                field,
                "this ratio has an empty denominator, so it was never measured",
            )

    # Same treatment for the FPR: a cell with no actual negatives carries NaN
    # here, and `pick(...) or 0.0` let it straight through because NaN is
    # truthy. Emitted as None with its reason named, never as a rate of 0.0
    # (which reads as a PERFECT false positive rate, the best possible result).
    fpr_raw = pick("false_positive_rate", "falsePositiveRate")
    fpr_out: Optional[float] = fpr_raw if fpr_raw is not None else 0.0
    if fpr_raw is not None and not is_measured(fpr_raw):
        cell_unmeasured.setdefault(
            "falsePositiveRate",
            "no actual negatives in this cell, so the false positive rate "
            "has an empty denominator and was never measured",
        )
        fpr_out = None

    return {
        "group": group_label,
        "positiveRate": pick("positive_rate", "positiveRate") or 0.0,
        "groundTruthRate": pick("ground_truth_rate", "groundTruthRate") or 0.0,
        "falsePositiveRate": fpr_out,
        "predictionDelta": pick("prediction_delta", "predictionDelta") or 0.0,
        "size": pick("size") or 0,
        "relativeToOverall": rel_overall,
        "relativeToBest": rel_best,
        # Field name -> why it has no number. Empty when every figure in this
        # row is a real measurement, so a consumer can tell the two apart
        # without reading this source.
        "unmeasured": cell_unmeasured,
        "disparityContribution": pick("disparity_contribution", "disparityContribution") or 0.0,
        "severity": _scalar(pick("severity")) or "info",
        # Confidence caveat: True when the cell's n is below the low-n
        # warning threshold (see data_treatment.low_n_warning_threshold).
        "lowNWarning": bool(pick("low_n_warning", "lowNWarning") or False),
    }


def _norm_int_finding(f: Any) -> Dict[str, Any]:
    fd = _as_mapping(f) if f is not None else {}

    def pick(*k):
        return next((fd[x] for x in k if x in fd and fd[x] is not None), None)

    ci = _as_mapping(pick("confidence_interval", "confidenceInterval")) or None

    # BGL-S2c (2026-09-17). This mapping is a field-by-field rebuild, so the
    # `unmeasured` map that intersectional.py now attaches to each finding was
    # simply not listed and was DROPPED at the boundary: the engine measured
    # honestly, named the reason, and the Pulse envelope handed the platform
    # `metricValues: {..., 'false_positive_rate': nan}` with nothing at all
    # saying that NaN was never a measurement. Measured on the 250-row fixture
    # with one cell that has no actual negatives: the engine emits one finding
    # carrying unmeasured={'false_positive_rate': ...}; the normalised finding
    # had no such key.
    #
    # Any metricValue that is a non-finite number is nulled here (JSON has no
    # NaN: json.dumps(..., allow_nan=False) refused the whole payload) and
    # named in the same map, so could-not-check crosses as an explicit null
    # WITH its reason, never as a silent blank and never as a number.
    metric_values = dict(pick("metric_values", "metricValues") or {})
    unmeasured = dict(pick("unmeasured") or {})
    for key, value in list(metric_values.items()):
        # A bool is not a measurement and `is_measured` rejects it, but a
        # boolean flag in metric_values is not a could-not-check either, so it
        # is left exactly as it is rather than nulled.
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float, np.integer, np.floating)) and not is_measured(value):
            unmeasured.setdefault(
                key,
                f"{key} is not a finite number, so it was never measured for this finding",
            )
            metric_values[key] = None

    return {
        "type": _scalar(pick("type")) or "over_prediction",
        "severity": _scalar(pick("severity")) or "info",
        "groups": pick("groups") or [],
        "metricValues": metric_values,
        # Field name -> why it has no number, empty when the finding is made
        # entirely of real measurements.
        "unmeasured": unmeasured,
        "description": pick("description") or "",
        "pValue": pick("p_value", "pValue"),
        "pValueCorrected": pick("p_value_corrected", "pValueCorrected"),
        "statisticallySignificant": pick("statistically_significant", "statisticallySignificant"),
        "nGroupsTested": pick("n_groups_tested", "nGroupsTested"),
        "effectSizeH": pick("effect_size_h", "effectSizeH"),
        "effectSizeInterpretation": pick("effect_size_interpretation", "effectSizeInterpretation"),
        "minimumDetectableEffect": pick("minimum_detectable_effect", "minimumDetectableEffect"),
        "powerWarning": pick("power_warning", "powerWarning"),
        "confidenceInterval": (
            {
                "lower": ci.get("lower", 0.0),
                "upper": ci.get("upper", 0.0),
                "level": ci.get("level", 0.95),
                "method": ci.get("method", "unknown"),
            }
            if isinstance(ci, dict)
            else None
        ),
    }


def _normalise_intersectional(raw: Dict[str, Any], label_free: bool) -> Dict[str, Any]:
    """Map intersectional_disparity_analysis() output into the camelCase
    Pulse contract, mirroring the Navigator's IntersectionalAnalysisResult
    so the platform renders one shared shape."""
    inter = raw.get("intersectional_analysis") or raw.get("intersectionalAnalysis") or {}

    def g(*k):
        return next((inter[x] for x in k if x in inter and inter[x] is not None), None)

    summ = raw.get("statistical_summary") or raw.get("statisticalSummary") or {}
    # Transparency triple lives at top level (mirrored under the
    # intersectional sub-key for back-compat). Promote to the Pulse shape so
    # the GUI can render a Data Treatment panel + Zero Invites callout.
    excluded = (
        raw.get("excluded_groups")
        or raw.get("excludedGroups")
        or inter.get("excluded_groups")
        or inter.get("excludedGroups")
        or []
    )
    zero_alerts = (
        raw.get("zero_selection_alerts")
        or raw.get("zeroSelectionAlerts")
        or inter.get("zero_selection_alerts")
        or inter.get("zeroSelectionAlerts")
        or []
    )
    dtreat = (
        raw.get("data_treatment")
        or raw.get("dataTreatment")
        or inter.get("data_treatment")
        or inter.get("dataTreatment")
        or {}
    )
    return {
        "skipped": False,
        "labelFree": label_free,
        "privilegedGroup": _norm_int_group(g("privileged_group", "privilegedGroup")),
        "disadvantagedGroup": _norm_int_group(g("disadvantaged_group", "disadvantagedGroup")),
        "allGroups": [
            x for x in (_norm_int_group(z) for z in (g("all_groups", "allGroups") or [])) if x
        ],
        "overallRate": g("overall_rate", "overallRate") or 0.0,
        "overallGroundTruthRate": g("overall_ground_truth_rate", "overallGroundTruthRate"),
        "maxDisparity": g("max_disparity", "maxDisparity") or 0.0,
        "maxGroundTruthDisparity": g("max_ground_truth_disparity", "maxGroundTruthDisparity"),
        "disparitySeverity": g("disparity_severity", "disparitySeverity") or "info",
        "outcomePolarity": g("outcome_polarity", "outcomePolarity"),
        "insights": raw.get("insights") or [],
        "recommendations": raw.get("recommendations") or [],
        "findings": [_norm_int_finding(x) for x in (raw.get("findings") or [])],
        "statisticalSummary": {
            "totalFindings": summ.get("total_findings", summ.get("totalFindings", 0)),
            "significantFindings": summ.get(
                "significant_findings", summ.get("significantFindings", 0)
            ),
            "correctionMethod": summ.get("correction_method", summ.get("correctionMethod", "none")),
            "alpha": summ.get("alpha", 0.05),
        }
        if summ
        else None,
        # Transparency (Pulse contract addition v2.0)
        # excludedGroups: cells that fell below the size gate, kept so the
        # GUI can say "we did NOT analyse these, here's why".
        # zeroInviteAlerts: cells where positive_count == 0 and n >= floor,
        # surfaced regardless of size gate (the audit-grade headline).
        # dataTreatment: full audit log of thresholds + counts + rates.
        "excludedGroups": [
            {
                "group": str(e.get("group", "")),
                "size": int(e.get("size", 0) or 0),
                "positiveCount": int(e.get("positive_count", e.get("positiveCount", 0)) or 0),
                "positiveRate": float(e.get("positive_rate", e.get("positiveRate", 0.0)) or 0.0),
                "groundTruthRate": float(
                    e.get("ground_truth_rate", e.get("groundTruthRate", 0.0)) or 0.0
                ),
                "reason": str(e.get("reason", "")),
            }
            for e in excluded
            if isinstance(e, dict)
        ],
        "zeroInviteAlerts": [
            {
                "group": str(z.get("group", "")),
                "size": int(z.get("size", 0) or 0),
                "positiveCount": int(z.get("positive_count", z.get("positiveCount", 0)) or 0),
                "groundTruthRate": float(
                    z.get("ground_truth_rate", z.get("groundTruthRate", 0.0)) or 0.0
                ),
                "analysed": bool(z.get("analysed", False)),
                "reason": str(z.get("reason", "")),
            }
            for z in zero_alerts
            if isinstance(z, dict)
        ],
        "dataTreatment": {
            "minGroupSize": int(dtreat.get("min_group_size", dtreat.get("minGroupSize", 0)) or 0),
            "lowNWarningThreshold": int(
                dtreat.get("low_n_warning_threshold", dtreat.get("lowNWarningThreshold", 0)) or 0
            ),
            "zeroSelectionFloor": int(
                dtreat.get("zero_selection_floor", dtreat.get("zeroSelectionFloor", 0)) or 0
            ),
            "outcomePolarity": str(
                dtreat.get("outcome_polarity", dtreat.get("outcomePolarity", "positive_favorable"))
                or "positive_favorable"
            ),
            "nTotalCellsSeen": int(
                dtreat.get("n_total_cells_seen", dtreat.get("nTotalCellsSeen", 0)) or 0
            ),
            "nCellsIncluded": int(
                dtreat.get("n_cells_included", dtreat.get("nCellsIncluded", 0)) or 0
            ),
            "nCellsExcludedSmall": int(
                dtreat.get("n_cells_excluded_small", dtreat.get("nCellsExcludedSmall", 0)) or 0
            ),
            "nCellsWarningLowN": int(
                dtreat.get("n_cells_warning_low_n", dtreat.get("nCellsWarningLowN", 0)) or 0
            ),
            "nZeroSelectionAlerts": int(
                dtreat.get("n_zero_selection_alerts", dtreat.get("nZeroSelectionAlerts", 0)) or 0
            ),
            "overallRate": float(dtreat.get("overall_rate", dtreat.get("overallRate", 0.0)) or 0.0),
            "overallGroundTruthRate": float(
                dtreat.get("overall_ground_truth_rate", dtreat.get("overallGroundTruthRate", 0.0))
                or 0.0
            ),
        }
        if dtreat
        else None,
    }


def _intersectional(
    work: pd.DataFrame,
    usable: List[str],
    y_pred: np.ndarray,
    y_true: Optional[np.ndarray],
    polarity: str,
    min_group: int = _MIN_GROUP_DEFAULT,
) -> Dict[str, Any]:
    """Navigator-grade intersectional disparity (dual-lens) over the
    cross-product of the chosen protected attributes -- e.g. age x sex x
    ethnicity yields subgroups like "25-34 · female · Chinese". Uses the
    SAME engine the Navigator's vfairness_intersectional_disparity dispatch
    uses (intersectional_disparity_analysis), so the two surfaces agree.
    Needs >=2 assessable attributes to be intersectional."""
    if len(usable) < 2:
        return {
            "skipped": True,
            "reason": "Intersectional analysis needs at least two protected "
            "attributes (for example age and sex). Only one assessable "
            "attribute was selected, so there are no intersections to read.",
        }
    from itertools import combinations

    from vfairness.evaluation.vfairness_metrics.intersectional import (
        intersectional_disparity_analysis,
    )

    n = min(len(work), len(y_pred))
    has_truth = y_true is not None
    # No ground truth: feed predictions as the reference so the subgroup
    # selection-rate ranking + disparity still compute (delta collapses to
    # 0 and the section is flagged labelFree -- exactly the Navigator's
    # label-free posture).
    yt = y_true[:n] if y_true is not None else y_pred[:n]
    single = {a: work[a].astype("string").fillna("missing").to_numpy()[:n] for a in usable}

    def _combo(cols: List[str]) -> np.ndarray:
        c = work[cols[0]].astype("string").fillna("missing")
        for a in cols[1:]:
            c = c.str.cat(work[a].astype("string").fillna("missing"), sep=" · ")
        return c.to_numpy()[:n]

    def _run(cols: List[str], mgs: int) -> Dict[str, Any]:
        return intersectional_disparity_analysis(
            yt,
            y_pred[:n],
            _combo(cols),
            single_attributes=single,
            min_group_size=mgs,
            outcome_polarity=polarity,
        )

    def _n_groups(raw: Dict[str, Any]) -> int:
        ia = raw.get("intersectional_analysis") or raw.get("intersectionalAnalysis") or {}
        return len(ia.get("all_groups") or ia.get("allGroups") or [])

    def _singleaxis_dominance(raw: Dict[str, Any]) -> Tuple[float, int, int]:
        """Quantify whether the deepest cross is "intersectional" in name
        only -- i.e. whether the variance across surviving cells is
        explained almost entirely by ONE attribute.

        Method: one-way variance decomposition. For each attribute that
        varies, compute SSbetween / SStotal on the selection-rate column
        (the eta-squared of grouping by that single attribute). The
        maximum across attributes is the "single-axis dominance" score.
        Score near 1.0 means one attribute carries essentially all the
        variance; score near 0.0 means variance is spread evenly across
        attributes (a genuinely intersectional finding).

        Returns (dominance_score, n_varying_attrs, n_cells).

        Dataset-agnostic: works on any set of cells, no thresholds
        baked into the data shape. The caller compares dominance against
        a fixed cutoff (0.70 by default) to decide whether to reject the
        deepest cross.
        """
        ia = raw.get("intersectional_analysis") or raw.get("intersectionalAnalysis") or {}
        gs = ia.get("all_groups") or ia.get("allGroups") or []
        labels: List[str] = []
        rates: List[float] = []
        for g in gs:
            if isinstance(g, dict):
                lab = g.get("group") or g.get("label") or ""
                r = g.get("positive_rate", g.get("positiveRate"))
            else:
                lab = getattr(g, "group", "")
                r = getattr(g, "positive_rate", None)
            if isinstance(lab, str) and lab and isinstance(r, (int, float)):
                labels.append(lab)
                rates.append(float(r))
        if len(labels) < 2:
            return 0.0, 0, len(labels)
        parts = [tuple(label.split(" · ")) for label in labels]
        ncols = min(len(p) for p in parts)
        rates_arr = np.asarray(rates, dtype=float)
        overall_mean = float(rates_arr.mean())
        ss_total = float(((rates_arr - overall_mean) ** 2).sum())
        if ss_total <= 1e-12:
            # All cells have the same rate -- no variance to decompose;
            # the cross can't tell us anything. Treat as fully dominated.
            return 1.0, 0, len(labels)
        n_varying = 0
        max_eta2 = 0.0
        for i in range(ncols):
            vals = [p[i] for p in parts]
            unique = set(vals)
            if len(unique) < 2:
                continue
            n_varying += 1
            ss_between = 0.0
            for v in unique:
                mask = [j for j, x in enumerate(vals) if x == v]
                if not mask:
                    continue
                grp_mean = float(rates_arr[mask].mean())
                ss_between += len(mask) * (grp_mean - overall_mean) ** 2
            eta2 = ss_between / ss_total
            if eta2 > max_eta2:
                max_eta2 = eta2
        return max_eta2, n_varying, len(labels)

    # 1. Try the deepest combination first (every chosen attribute crossed).
    #    With many attributes every cell is tiny, so step the minimum group
    #    size down before giving up -- a 12-person "young Chinese woman"
    #    cell is still worth surfacing (flagged low-reliability), which is
    #    the whole point of intersectional analysis.
    # Size ladder starts at the caller-resolved min_group (defaults to 20,
    # _MIN_GROUP_DEFAULT,
    # overridable via inputs.minGroupSize) and steps down to keep the analysis
    # alive on sparse intersections. Duplicates removed; preserved descending.
    SIZE_LADDER = sorted(
        {s for s in (min_group, 15, 10, 5) if s >= 5},
        reverse=True,
    )
    best: Optional[Dict[str, Any]] = None
    best_cols: List[str] = usable
    best_mgs = min_group
    # Track WHY a deepest-cross result was rejected so the GUI can name
    # the fallback honestly ("deepest cross only varied on one attribute").
    deepest_singleaxis_note: Optional[str] = None
    for mgs in SIZE_LADDER:
        raw = _run(usable, mgs)
        if _n_groups(raw) < 2:
            continue
        # ANTI-SINGLE-AXIS GUARD (information-theoretic). The previous
        # heuristic ("count varying attrs < 2") was easily fooled by
        # surviving cells that varied on 3 noise attributes while the
        # real disparity was carried by a 4th. Replaced with a one-way
        # variance decomposition (eta-squared) per attribute: if ONE
        # attribute explains >= 70% of the cell-to-cell variance in
        # selection rates, the cross is single-axis dominated regardless
        # of how many attributes happen to take different values.
        # Threshold is dataset-agnostic.
        eta2, n_varying, _ncells = _singleaxis_dominance(raw)
        if len(usable) >= 3 and (eta2 >= 0.70 or n_varying < 2):
            deepest_singleaxis_note = (
                f"Crossing every selected attribute produced cells whose "
                f"variance is {int(eta2 * 100)}% explained by a single "
                f"attribute, so the headline would read as 'intersectional' "
                f"but is statistically single-axis. Falling through to the "
                f"widest 2-way cross-attribute pair so the surfaced finding "
                f"is a genuine intersection."
            )
            continue
        best, best_mgs = raw, mgs
        break

    # 2. Full cross-product still too sparse: fall back to the 2-way
    #    intersection with the WIDEST real disparity (the Navigator renders
    #    every pair; here we surface the one that matters most).
    if best is None and len(usable) >= 2:
        best_disp = -1.0
        for pair in combinations(usable, 2):
            for mgs in SIZE_LADDER:
                raw = _run(list(pair), mgs)
                if _n_groups(raw) >= 2:
                    ia = (
                        raw.get("intersectional_analysis")
                        or raw.get("intersectionalAnalysis")
                        or {}
                    )
                    disp = float(ia.get("max_disparity") or ia.get("maxDisparity") or 0.0)
                    if disp > best_disp:
                        best, best_disp = raw, disp
                        best_cols, best_mgs = list(pair), mgs
                    break

    # 3. Nothing computable even at the smallest floor. Do NOT return a
    #    misleading "0 subgroups / 0 pt gap" and do NOT hand-wave -- quantify
    #    exactly why, with the statistical KPI that drives the call.
    if best is None:
        sizes = pd.Series(_combo(usable)).value_counts()
        total_sub = int(sizes.shape[0])
        largest = int(sizes.iloc[0]) if total_sub else 0
        at = {t: int((sizes >= t).sum()) for t in (30, 15, 10, 5)}
        # 95% margin of error on a SINGLE subgroup's selection rate at the
        # largest available cell, worst case p=0.5: ±1.96·sqrt(0.25/n).
        # This is the KPI: even the biggest cell's rate is ± this much, so a
        # between-group gap is indistinguishable from sampling noise.
        moe = (1.96 * (0.25 / largest) ** 0.5) if largest > 0 else 1.0
        # Rows needed per subgroup for a ±5pt rate (the usual readable bar).
        need = int(round((1.96**2) * 0.25 / (0.05**2)))  # ~385
        reason = (
            f"The {len(usable)} attributes you crossed form {total_sub:,} "
            f"combined subgroups over {n:,} rows. The largest has only "
            f"{largest} people, and {at[5]} subgroup(s) reach even 5; none "
            f"reach the {min_group}-person reporting minimum. At the largest "
            f"cell the 95% margin of error on a single subgroup's selection "
            f"rate is already ±{round(moe * 100)} points, so any "
            f"between-subgroup gap here is within sampling noise and cannot "
            f"be called real. Reliable intersectional reading needs roughly "
            f"{need} rows per subgroup: cross only the two or three "
            f"highest-priority attributes, or collect more data."
        )
        return {
            "skipped": True,
            "reason": reason,
            "diagnostics": {
                "rows": int(n),
                "subgroups": total_sub,
                "largestSubgroup": largest,
                "subgroupsAtLeast": {str(k): v for k, v in at.items()},
                "marginOfErrorLargest": float(moe),
                "minReliable": int(min_group),
                "rowsNeededPerSubgroup": need,
            },
        }

    out = _normalise_intersectional(best, label_free=not has_truth)
    out["crossedAttributes"] = best_cols
    out["minGroupSizeUsed"] = best_mgs
    # Echo the configured floor (the engine may have stepped down to a smaller
    # ladder rung) so the GUI can show both the policy and the effective value.
    out["minGroupSizeRequested"] = int(min_group)
    if deepest_singleaxis_note and best_cols != usable:
        # The deepest cross was rejected for being single-attribute-varying;
        # tell the user honestly which pair we used instead and why.
        out["note"] = deepest_singleaxis_note + (" Pair used: " + " × ".join(best_cols) + ".")
    if best_cols != usable:
        out["note"] = (
            "Crossing all selected attributes left every subgroup too small "
            "to read, so this shows the two attributes with the widest "
            "intersectional gap: " + " × ".join(best_cols) + "."
        )
    elif best_mgs < min_group:
        out["note"] = (
            f"Some intersectional subgroups are small (down to {best_mgs} "
            "people). They are shown because intersectional risk concentrates "
            "in small cells, but read the smallest ones with caution."
        )
    return out


def _fragility_block(
    xf: int, nf: int, xr: int, nr: int, focal: str, reference: str, basis: str
) -> Dict[str, Any]:
    """The G-15 tipping points of one focal-versus-reference rate gap, camelCase.

    Read on the plain Newcombe interval of the pair at Pulse's level, with 0 as
    the bound: how many of one group's records would have to be the other way,
    or how many favourable cases of the focal group would have to be missing,
    before that interval reaches zero. Context only; nothing reads it back.
    """
    from vfairness.evaluation.vfairness_metrics.fragility import finding_fragility

    y = np.r_[np.ones(xf), np.zeros(nf - xf), np.ones(xr), np.zeros(nr - xr)]
    g = np.array([focal] * nf + [reference] * nr, dtype=object)
    res = finding_fragility(
        y,
        g,
        favourable=1.0,
        bound=0.0,
        metric="selection_rate_difference",
        focal=focal,
        reference=reference,
        confidence_level=_CI,
    )
    flip = res.get("label_flip_tipping") or None
    unobserved = res.get("unobserved_cases") or None
    return {
        "status": res["status"],
        "reason": res.get("reason"),
        "basis": basis,
        "focalGroup": res.get("focal_group"),
        "referenceGroup": res.get("reference_group"),
        "labelFlipTipping": (
            {
                "group": flip["group"],
                "from": flip["from"],
                "to": flip["to"],
                "count": flip["tipping_count"],
                "share": flip["tipping_share"],
                "ofLabels": flip["n_labels"],
            }
            if flip
            else None
        ),
        "labelFlips": [
            {
                "group": f["group"],
                "from": f["from"],
                "to": f["to"],
                "count": f["tipping_count"],
                "share": f["tipping_share"],
            }
            for f in res.get("label_flips") or []
        ],
        "unobservedCases": (
            {
                "group": unobserved["group"],
                "outcome": unobserved["outcome"],
                "count": unobserved["tipping_count"],
                "shareOfGroup": unobserved["share_of_group"],
                "capped": unobserved["capped"],
            }
            if unobserved
            else None
        ),
        "plain": res.get("statement"),
    }


def _attach_fragility(per_variable: List[Dict[str, Any]], views: Dict[str, Any]) -> None:
    """A ``fragility`` block on each per-variable row whose gap has an interval (G-15).

    ``views`` maps an attribute to (its group label per row, its 0/1 decision
    per row) on the rows the row was computed on. Rows without a Newcombe
    interval (non-binary decisions, too few rows) get none. The row's existing
    keys are untouched.
    """
    for row in per_variable:
        attr = row.get("attribute")
        if row.get("ciMethod") != "newcombe_hybrid_score" or attr not in views:
            continue
        g, yp = views[attr]
        ref, worst = str(row["referenceGroup"]), str(row["worstGroup"])
        yp = np.asarray(yp, dtype=float)
        rm, wm = g == ref, g == worst
        row["fragility"] = _fragility_block(
            int(yp[wm].sum()),
            int(wm.sum()),
            int(yp[rm].sum()),
            int(rm.sum()),
            worst,
            ref,
            "the plain 95% Newcombe interval of the worst group against the reference, "
            "before the selection and false-discovery-rate corrections",
        )


def _selection_block(
    work_all: pd.DataFrame,
    usable: List[str],
    pred_col: Any,
    label_col: Any,
    has_truth: bool,
    polarity_flipped: bool,
    min_group: int,
) -> Dict[str, Any]:
    """The labelled rows against every decided row, when labels are partly missing (G-16).

    Reports, per protected attribute, the labelled share of each group with its
    interval and a test of whether it differs between groups, the worst-case
    bounds on each group's favourable label rate over every decided row, and the
    collider warning. Pulse never declares that a missing label means "not
    selected", so the block reads the rows as unlabelled, the bounds hold for any
    reason a label is missing, and no weighted estimate is shown. Context only.
    """
    from vfairness.preprocessing.bias_detection.selection import selection_diagnostics

    if not has_truth or label_col is None or label_col not in work_all.columns:
        return {"available": False, "reason": "No ground-truth label column was provided."}
    lab = work_all[label_col]
    n_missing = int(lab.isna().sum())
    if n_missing == 0:
        return {
            "available": False,
            "reason": "Every decided row carries a label, so there is no unlabelled "
            "population to compare the labelled one with.",
        }
    skip = {str(c) for c in usable} | {str(pred_col), str(label_col)}
    features = [c for c in work_all.columns if str(c) not in skip][:30]
    fav = 0 if polarity_flipped else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = selection_diagnostics(
            work_all,
            protected_attributes=list(usable),
            selected=None,
            outcome=label_col,
            features=features,
            favourable_values={label_col: fav},
            missing_outcome_means_unselected=True,
            n_bootstrap=0,
            min_group_size=int(min_group),
        )
    if res.get("status") != "measured":
        return {"available": False, "reason": res.get("reason")}
    per_attr = []
    for attr, a in (res.get("attributes") or {}).items():
        per_attr.append(
            {
                "attribute": attr,
                "referenceGroup": a["reference_group"],
                "selectionTest": {
                    "test": a["selection_by_group"]["test"],
                    "statistic": a["selection_by_group"]["statistic"],
                    "df": a["selection_by_group"]["df"],
                    "pValue": a["selection_by_group"]["pvalue"],
                },
                "colliderWarning": a["collider"]["warning"],
                "colliderReason": a["collider"]["reason"],
                "colliderFeatures": [
                    d["feature"]
                    for d in a["collider"]["outcome_related_features_driving_selection"]
                ],
                "groups": [
                    {
                        "group": g,
                        "n": gi["n"],
                        "nLabelled": gi["n_labelled"],
                        "labelledShare": gi["labelled_share"],
                        "labelledRate": gi["labelled_rate"],
                        "bounds": {"lower": gi["bounds"]["lower"], "upper": gi["bounds"]["upper"]},
                    }
                    for g, gi in a["groups"].items()
                ],
                "differences": [
                    {
                        "group": d["group"],
                        "referenceGroup": d["reference_group"],
                        "labelled": d["labelled"],
                        "bounds": {
                            "lower": d["bounds"]["lower"],
                            "upper": d["bounds"]["upper"],
                            "signIdentified": d["bounds"]["sign_identified"],
                        },
                    }
                    for d in a["differences"]
                ],
            }
        )
    return {
        "available": True,
        "labelColumn": str(label_col),
        "rowsDecided": int(len(work_all)),
        "rowsLabelled": int(len(work_all) - n_missing),
        "rowsUnlabelled": n_missing,
        "basis": (
            "rows without a label are read as unlabelled; that a missing label means "
            "'not selected' was not declared, so the bounds hold whatever the reason a "
            "label is missing, and no weighted estimate is shown"
        ),
        "perAttribute": per_attr,
        "method": (
            "labelled share per group with a Wilson interval and a chi-squared test; "
            "worst-case (Manski) bounds on each group's favourable label rate over every "
            "decided row; a collider warning when the labelled share differs between groups "
            "and a recorded feature both drives labelling and relates to the label "
            "(Benjamini-Hochberg)"
        ),
        "plain": res.get("statement"),
    }


_POOLED_TIERS = ("underpowered", "invalid")

#: The reason an attribute is not assessed when fewer than two of its groups
#: have the 10 rows below which a group's note says it is excluded.
_TOO_FEW_INTERPRETABLE_GROUPS = (
    "Fewer than two groups have at least 10 rows. A group under 10 rows is not "
    "interpretable and is excluded from the verdict, so no gap was read."
)


#: The reason the proxy screen does not run for an attribute under the same
#: floor (follow-ups 3, 2026-11-29).
_PROXY_TOO_FEW_GROUPS = (
    "Fewer than two groups have at least 10 rows, so no feature was screened "
    "against this attribute: on groups that small a chance pattern in any "
    "feature reads as a strong proxy. A group under 10 rows is not "
    "interpretable, the floor the verdict uses."
)

#: The reason a single (feature, attribute) pair was not measured: the same
#: floor, on the rows where both are recorded (2026-11-30).
_PROXY_PAIR_TOO_FEW_GROUPS = (
    "could not check: on the {n} row(s) where both the feature and the attribute "
    "are recorded, fewer than two groups of the attribute have at least 10 rows "
    "(group sizes {sizes}), the floor the verdict uses. Not a pair without association."
)

#: The reason when the attribute is a raw number with more distinct values
#: than a group key may have (follow-ups 5, 2026-11-29).
_PROXY_UNBANDED_NUMERIC = (
    "This attribute holds {k} distinct numeric values and was not banded: each "
    "value would count as a group of its own, and the verdict reads this "
    "attribute only in bands. No feature was screened against it. Prepare it "
    "with prepare_protected_attributes (an age into age bands, another number "
    "into quantile bands), as run_pulse does before this screen and before its "
    "verdict."
)

#: The level a proxy association must reach before Pulse grades it (follow-ups
#: 4, 2026-11-29), on its Benjamini-Hochberg adjusted p-value over every
#: (feature, attribute) pair the run tests (follow-ups 5): each pair at 0.05 on
#: its own let about 6 of 120 pure-noise pairs through as proxies.
_PROXY_ALPHA = 0.05

#: Permutation draws per proxy test before the family needs more
#: (``_family_permutations`` raises them so a corrected p can reach the level).
_PROXY_PERMUTATIONS = 199

#: Words for the reasons ``_association`` gives when Bergsma's V is undefined.
_BERGSMA_REASONS = {
    "empty_table": "the contingency table is empty",
    "single_level": "fewer than two observed levels on a side",
    "too_few_rows": "too few rows for the bias correction",
    "correction_consumed_table": (
        "the bias correction consumes the table: a side has nearly as many levels as "
        "rows, so its association with anything cannot be told from its uniqueness"
    ),
    "non_finite": "the statistic is not finite on this table",
}


def _proxy_pvalue(
    feature: pd.Series,
    protected: pd.Series,
    f_num: bool,
    p_num: bool,
    rank: bool = False,
    n_permutations: int = _PROXY_PERMUTATIONS,
) -> Tuple[Optional[float], str]:
    """``(p, test)`` for a (feature, protected attribute) association, or ``(None, why)``.

    Two categories: the test of independence on their table
    (``_association.independence_pvalue``, the rule ``contingency_test``
    uses). Otherwise the permutation p-value of the reported statistic with
    both margins fixed (``_association.permutation_pvalue``): the correlation
    ratio for a number against a category, |Pearson| for two numbers, or
    |Spearman| when ``rank`` is set. Rows missing either side are dropped.
    ``n_permutations`` is the draw count of a permutation test (at least the
    Monte Carlo chi-square's own 1999), sized by the caller to its family.
    """
    from vfairness import _association as _assoc

    if not f_num and not p_num:
        pair = pd.concat([feature, protected], axis=1).dropna()
        if len(pair) < 10:
            return None, f"only {len(pair)} aligned non-null row(s), below the minimum of 10"
        ct = pd.crosstab(pair.iloc[:, 0].astype("string"), pair.iloc[:, 1].astype("string"))
        p, test = _assoc.independence_pvalue(
            ct.to_numpy(), n_permutations=max(1999, int(n_permutations))
        )
        return (p, test) if p is not None else (None, _BERGSMA_REASONS.get(test, test))
    if f_num and p_num and rank:
        pair = (
            pd.concat(
                [
                    pd.to_numeric(feature, errors="coerce"),
                    pd.to_numeric(protected, errors="coerce"),
                ],
                axis=1,
            )
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        p, _n = _assoc.permutation_pvalue(
            pair.iloc[:, 0].rank(), pair.iloc[:, 1].rank(), n_permutations=int(n_permutations)
        )
        test = "permutation_spearman"
    else:
        p, _n = _assoc.permutation_pvalue(
            feature,
            protected,
            a_nominal=not f_num,
            b_nominal=not p_num,
            n_permutations=int(n_permutations),
        )
        test = "permutation_pearson" if f_num and p_num else "permutation_correlation_ratio"
    if p is None:
        return None, "the permutation test could not run on this pair"
    return float(p), test


def _proxy_link(
    fcol: pd.Series,
    pcol: pd.Series,
    f_num: bool,
    p_num: bool,
    *,
    run_test: bool = True,
    n_permutations: int = _PROXY_PERMUTATIONS,
) -> Dict[str, Any]:
    """One (feature, protected attribute) association, bias-corrected and tested.

    FOLLOW-UPS 4, 2026-11-29. The crosswalk and the outcome screen's linker
    graded Cramer's V UNCORRECTED and with no significance test, and plain V
    sits near sqrt(df / n) on independent data: a random three-level feature
    read V 0.16 against a two-group attribute on 50 rows per group and the
    opinion carried a "high-risk proxy feature" on it. Two categories now get
    Bergsma's bias-corrected V (``_association``, the statistic the causal
    skeleton and the proxy detector use); a number against a category gets eta
    squared less the share its ``k - 1`` levels explain by chance (epsilon
    squared, the causal skeleton's correction); two numbers |Spearman|. Each
    carries the p-value of its own test, and a caller grades nothing whose p
    does not reach ``_PROXY_ALPHA``.

    ``strengthLowerBound`` is the one-sided 95% lower confidence bound of the
    same population quantity (``_association``: noncentral chi-square for V,
    noncentral F for eta squared, Fisher's z for Spearman), which the severity
    tier is read from (follow-ups 5). ``run_test=False`` measures without testing,
    for a caller that sizes the permutation draws to its family first.

    Returns:
        ``{"strength", "strengthLowerBound", "method", "pValue", "test",
        "reason"}``. ``strength`` is nan with ``reason`` when the association
        could not be measured (never 0.0, the scale's "no association");
        ``pValue`` is None with ``reason`` when no test ran. ``method`` is
        ``cramers_v``, ``eta_squared`` or ``spearman``.
    """
    from vfairness import _association as _assoc

    out: Dict[str, Any] = {
        "strength": float("nan"),
        "strengthLowerBound": None,
        "method": "",
        "pValue": None,
        "test": None,
        "reason": "",
    }
    if f_num and p_num:
        out["method"] = "spearman"
        pair = (
            pd.concat(
                [pd.to_numeric(fcol, errors="coerce"), pd.to_numeric(pcol, errors="coerce")], axis=1
            )
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if len(pair) < 10:
            out["reason"] = (
                f"only {len(pair)} aligned non-null row(s), below the minimum of 10 for a "
                "rank correlation. Returning nan (could not check), never 0.0."
            )
            return out
        rho = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
        if not is_measured(rho):
            out["reason"] = (
                "Spearman rho is undefined for this pair: at least one side does not vary"
            )
            return out
        out["strength"] = float(abs(rho))
        out["strengthLowerBound"] = _assoc.correlation_lower_bound(rho, len(pair), spearman=True)
    elif f_num != p_num:
        out["method"] = "eta_squared"
        num, cat = (fcol, pcol) if f_num else (pcol, fcol)
        pair = pd.DataFrame(
            {"x": pd.to_numeric(num, errors="coerce"), "g": cat.astype("string")}
        ).replace([np.inf, -np.inf], np.nan)
        pair = pair.dropna()
        n, k = len(pair), int(pair["g"].nunique())
        if n < 10 or k < 2:
            out["reason"] = (
                f"Eta-squared not computed: {n} usable numeric rows over {k} observed "
                "group level(s); it needs 10 rows and at least 2 levels. Returning nan "
                "(could not check), never 0.0."
            )
            return out
        xv = pair["x"].to_numpy(dtype=float)
        ss_total = float(((xv - xv.mean()) ** 2).sum())
        if ss_total <= 1e-12:
            out["reason"] = (
                "Eta-squared is undefined: the numeric side of the pair has no variance "
                "at all, so the statistic is 0/0. Returning nan (could not check), never 0.0."
            )
            return out
        if n <= k:
            out["reason"] = (
                f"Eta-squared not corrected: {k} levels over {n} rows leave no residual "
                "degrees of freedom. Returning nan (could not check), never 0.0."
            )
            return out
        means = pair.groupby("g")["x"].agg(["mean", "size"])
        ss_between = float((means["size"] * (means["mean"] - xv.mean()) ** 2).sum())
        eta2 = min(1.0, ss_between / ss_total)
        out["strength"] = float(max(0.0, eta2 - (k - 1) / (n - k) * (1.0 - eta2)))
        out["strengthLowerBound"] = _assoc.eta_squared_lower_bound(eta2, k, n)
    else:
        out["method"] = "cramers_v"
        pair = pd.concat([fcol, pcol], axis=1).dropna()
        if len(pair) < 10:
            out["reason"] = (
                f"Cramer's V not computed for a pair with {len(pair)} aligned non-null rows "
                "(minimum 10). Returning nan (could not check), never 0.0."
            )
            return out
        ct = pd.crosstab(pair.iloc[:, 0].astype("string"), pair.iloc[:, 1].astype("string"))
        v, why = _assoc.bergsma_cramers_v(ct.to_numpy())
        if why:
            out["reason"] = (
                f"Cramer's V (bias-corrected) is undefined: {_BERGSMA_REASONS[why]}. "
                "Returning nan (could not check), never 0.0."
            )
            return out
        out["strength"] = float(v)
        out["strengthLowerBound"] = _assoc.cramers_v_lower_bound(ct.to_numpy())
    if not run_test:
        return out
    p, test = _proxy_pvalue(fcol, pcol, f_num, p_num, rank=True, n_permutations=n_permutations)
    if p is None:
        out["reason"] = (
            f"the association was measured but its significance test did not run ({test}), "
            "so it is not graded: a strength alone is not a proxy finding."
        )
    else:
        out["pValue"], out["test"] = p, test
    return out


def _crosswalk_numeric(s: pd.Series) -> bool:
    """Whether the proxy crosswalk reads a column as a number: a numeric
    dtype with more than two observed values. One reading for every test of
    a (feature, attribute) pair, so a pair gets one statistic and one p."""
    return bool(pd.api.types.is_numeric_dtype(s) and int(s.dropna().nunique()) > 2)


#: Severity tiers of a proxy link, read from the strength's one-sided 95%
#: lower confidence bound (``strengthLowerBound``), never from the point
#: estimate (follow-ups 5, 2026-11-29). The cut-offs are the ones the tiers
#: always had, on the statistic's own scale (corrected Cramer's V, eta
#: squared, |Spearman|). On the point estimate any significant association at
#: 50 rows per group was "high": a two-group V must reach about 0.2 to be
#: significant there, above the 0.15 cut-off. The bound shrinks with the
#: sample, so a tier claims only the strength the sample supports at 95
#: percent: a two-group V of 0.22 at chi-square p 0.027 on 50 rows per group
#: has a bound of 0.076 ("medium", "high" on the point estimate), and a
#: reading just significant there has a bound near 0 ("warn"); 0.62 agreement
#: on 300 rows per group keeps "high". The bound is the population V of the
#: Pearson chi-square, the population eta squared of the F test or Fisher's z
#: of |Spearman| (``_association``), for the pair on its own: the
#: correction across the run decides whether a link is shown, the bound only
#: how strong it is. A link with no computable bound takes the lowest tier.
_PROXY_TIERS = ((0.30, "critical"), (0.15, "high"), (0.07, "medium"))
_PROXY_TIER_RULE = (
    "Severity is read from the one-sided 95% lower confidence bound of the "
    "pair's association (corrected Cramer's V, eta squared or |Spearman|; for a "
    "univariate entry it is in severityBasis): critical from 0.30, high from "
    "0.15, medium from 0.07, else warn, so a tier claims only the strength the "
    "sample supports."
)


def _proxy_tier(lower_bound: Optional[float]) -> str:
    """The severity tier for a link whose strength's lower bound is given."""
    if lower_bound is None or not is_measured(lower_bound):
        return "warn"
    for cut, tier in _PROXY_TIERS:
        if float(lower_bound) >= cut:
            return tier
    return "warn"


def _chain_outcome_gap(
    feat: str, attr: str, row: Optional[Dict[str, Any]], gaps_read: bool
) -> Tuple[str, str]:
    """What a synthesised chain may say about the attribute's outcome gap.

    FOLLOW-UPS 5, 2026-11-29. The chain sentence said "'{attr}' has an
    adverse-impact outcome gap" whatever the run measured, beside a perVariable
    row that could read "pass". It now says so only when the attribute's row
    shows one (assessable, significant after the correction across attributes,
    tone warn or critical); otherwise it says what is known: a gap measured but
    not confirmed, no adverse gap, or no reading.

    Returns ``(state, sentence)`` with ``state`` one of ``shown``,
    ``unconfirmed``, ``not_shown``, ``not_assessed`` and ``not_read``.
    """
    if row is not None and row.get("assessable"):
        gap = row.get("gap")
        shown = f" (gap {float(gap):.2f})" if gap is not None and is_measured(gap) else ""
        adverse = str(row.get("tone")) in ("warn", "critical")
        if adverse and row.get("significant") is True:
            return "shown", (
                f"'{attr}' has a significant adverse outcome gap in this run{shown}. "
                f"Removing '{feat}' alone will not de-bias the decision: the protected "
                "trait reaches the outcome through this chain."
            )
        if adverse:
            return "unconfirmed", (
                f"An outcome gap was measured for '{attr}' in this run{shown} but is not "
                "statistically confirmed, so this is a route the trait could take to the "
                "decision, not one shown to carry a gap."
            )
        return "not_shown", (
            f"The outcome reading for '{attr}' in this run{shown} shows no adverse gap, "
            "so this is a route the trait could take to the decision, not one shown to "
            "carry a gap."
        )
    if row is not None:
        reason = str(row.get("reason") or "").strip().rstrip(".")
        why = f" ({reason})" if reason else ""
        return "not_assessed", (
            f"The outcome gap for '{attr}' was not assessed{why}, so whether the trait "
            "reaches the decision through this chain is not known."
        )
    return "not_read", (
        f"No outcome gap was read for '{attr}' on this run, so whether the trait "
        "reaches the decision through this chain is not known."
        if gaps_read
        else f"No outcome gap for '{attr}' was given to this screen, so whether the "
        "trait reaches the decision through this chain is not known."
    )


def _proxy_family(
    work: pd.DataFrame,
    features: List[str],
    attrs: List[str],
    extra_pairs: Optional[List[Tuple[str, str, bool, bool]]] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Every (feature, attribute) pair the proxy stage tests in a run, tested
    once and corrected together.

    FOLLOW-UPS 5, 2026-11-29. The univariate screen, the crosswalk and the
    outcome screen's linker each held a pair to 0.05 on its own, so a run over
    10 features and 3 attributes of pure noise showed about one and a half
    proxy links, and 120 pairs about six. Each pair is now ONE hypothesis
    (the feature is independent of the attribute), measured with
    ``_proxy_link`` under one reading of its column types
    (``_crosswalk_numeric``), and the p-values of every pair whose test ran
    are adjusted together by Benjamini-Hochberg (the library's
    ``benjamini_hochberg_correction``, the correction ``find_proxy_chains``
    applies to its links). Under pure noise that holds the chance of any false
    link in a run near 0.05. The permutation draws are sized to the family
    (``_family_permutations``), since a p-value floored at 1/200 can never
    pass a correction over more than 10 pairs.

    ``extra_pairs`` are ``(feature, attribute, f_num, p_num)`` for a pair a
    caller measured under another reading that this reading could not
    measure; it joins the family under its own reading.

    EACH PAIR ON ITS OWN ROWS (2026-11-30). ``work`` may leave a protected
    attribute unrecorded (NA) on some rows. A pair is read on the rows where
    that attribute and that feature are both recorded, never only on the
    rows where every attribute is: that listwise deletion kept 204 of 2,700
    rows of the recruitment fixture and hid a gender stand-in at p about
    1e-21. The size floor is applied to the pair's own rows; a pair under it
    is could-not-check (strength nan, with the reason), never a pair without
    association. Each link carries ``rows`` (both recorded),
    ``rowsAttributeUnrecorded`` and ``rowsFeatureUnrecorded`` (the attribute
    recorded, the feature not), so what a pair left out is disclosed.

    The draws are capped (``_MAX_FAMILY_PERMUTATIONS``), so on a wide frame a
    resampled p can sit at its floor and still miss the corrected level. Such
    a pair is marked ``resolutionLimited`` with its reason: its test could not
    tell it apart from a real association, which is a could-not-check, never
    a pair without association.

    Returns ``{(feature, attribute): link}`` with ``_proxy_link``'s keys plus
    ``pValueAdjusted`` (None when no test ran), ``resolutionLimited``,
    ``fNum``, ``pNum``, ``rows``, ``rowsAttributeUnrecorded`` and
    ``rowsFeatureUnrecorded``.
    """
    from vfairness.evaluation.vfairness_metrics import group_reliability
    from vfairness.evaluation.vfairness_metrics._statistics import (
        benjamini_hochberg_correction,
    )
    from vfairness.preprocessing.bias_detection.proxy import _family_permutations

    family: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _unmeasured(reason: str) -> Dict[str, Any]:
        return {
            "strength": float("nan"),
            "strengthLowerBound": None,
            "method": "",
            "pValue": None,
            "test": None,
            "reason": reason,
        }

    def _measure(feat: str, pa: str, f_num: bool, p_num: bool) -> Dict[str, Any]:
        pa_rec = work[pa].notna().to_numpy(dtype=bool)
        both = pa_rec & work[feat].notna().to_numpy(dtype=bool)
        rows = {
            "rows": int(both.sum()),
            "rowsAttributeUnrecorded": int((~pa_rec).sum()),
            "rowsFeatureUnrecorded": int((pa_rec & ~both).sum()),
        }
        sizes = {str(k): int(v) for k, v in work[pa][both].astype("string").value_counts().items()}
        # Under 10 aligned rows ``_proxy_link`` gives the more basic reason
        # itself; from 10 rows the floor decides before any statistic is read.
        if (
            rows["rows"] >= 10
            and sum(1 for r in group_reliability(sizes).values() if r["interpretable"]) < 2
        ):
            link = _unmeasured(_PROXY_PAIR_TOO_FEW_GROUPS.format(n=rows["rows"], sizes=sizes))
            link["method"] = (
                "spearman" if f_num and p_num else "eta_squared" if f_num != p_num else "cramers_v"
            )
        else:
            try:
                link = _proxy_link(work[feat], work[pa], f_num, p_num, run_test=False)
            except Exception as exc:  # noqa: BLE001 (recorded, never swallowed)
                link = _unmeasured(f"{type(exc).__name__}: {exc}")
        link.update(
            {"fNum": f_num, "pNum": p_num, "pValueAdjusted": None, "resolutionLimited": False}
        )
        link.update(rows)
        return link

    for feat in features:
        if feat not in work.columns:
            continue
        f_num = _crosswalk_numeric(work[feat])
        for pa in attrs:
            if pa in work.columns and pa != feat:
                family[(feat, pa)] = _measure(feat, pa, f_num, _crosswalk_numeric(work[pa]))
    for feat, pa, f_num, p_num in extra_pairs or []:
        held = family.get((feat, pa))
        if (
            feat in work.columns
            and pa in work.columns
            and not (held is not None and is_measured(held["strength"]))
        ):
            family[(feat, pa)] = _measure(feat, pa, f_num, p_num)

    measured = [key for key, link in family.items() if is_measured(link["strength"])]
    draws = _family_permutations(
        len(measured), _PROXY_ALPHA, _PROXY_PERMUTATIONS, "fdr", "run_pulse proxy screen"
    )
    for key in measured:
        link = family[key]
        try:
            p, test = _proxy_pvalue(
                work[key[0]],
                work[key[1]],
                link["fNum"],
                link["pNum"],
                rank=True,
                n_permutations=draws,
            )
        except Exception as exc:  # noqa: BLE001 (recorded, never swallowed)
            p, test = None, f"{type(exc).__name__}: {exc}"
        if p is None:
            link["reason"] = (
                f"the association was measured but its significance test did not run "
                f"({test}), so it is not graded: a strength alone is not a proxy finding."
            )
        else:
            link["pValue"], link["test"] = float(p), test
    tested = [key for key in measured if family[key]["pValue"] is not None]
    if tested:
        res = benjamini_hochberg_correction(
            np.array([family[key]["pValue"] for key in tested], dtype=float), _PROXY_ALPHA
        )
        for key, adj in zip(tested, np.asarray(res.adjusted_p_values, dtype=float)):
            link = family[key]
            link["pValueAdjusted"] = float(adj)
            # The floor of a resampled p: the Monte Carlo chi-square draws at
            # least its own 1999, the permutation tests ``draws``.
            floor_draws = max(1999, draws) if link["test"] == "chi_square_monte_carlo" else draws
            resampled = link["test"] == "chi_square_monte_carlo" or str(link["test"]).startswith(
                "permutation"
            )
            if (
                resampled
                and adj >= _PROXY_ALPHA
                and link["pValue"] <= 1.0 / (floor_draws + 1) + 1e-12
            ):
                link["resolutionLimited"] = True
                link["reason"] = (
                    f"its resampled p-value sits at the floor of {floor_draws} draws "
                    f"(1/{floor_draws + 1}), which cannot reach the corrected level over "
                    f"the {len(tested)} pairs tested: could not check, not a pair without "
                    "association."
                )
    return family


def _pooled_entry(cell: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "rate": cell["pooled_rate"],
        "interval": cell["pooled_interval"],
        "shrinkageWeight": cell["shrinkage_weight"],
        "rawRate": cell["raw_rate"],
        "rawInterval": cell["raw_interval"],
    }


def _attach_pooled_estimates(
    per_variable: List[Dict[str, Any]],
    intersectional: Optional[Dict[str, Any]],
    work: pd.DataFrame,
    usable: List[str],
    y_pred: np.ndarray,
    min_group: int,
) -> None:
    """Partially pooled rates for the small groups, as context only (G-04).

    Every group that ``group_reliability`` tiers underpowered or invalid gets a
    ``pooledEstimate`` (the pooled rate with its interval and shrinkage weight,
    the raw rate beside it), fitted over all groups of its attribute. The
    intersectional section gets ``pooledSmallCells`` for the cells of its
    cross below the reporting minimum. Neither enters a gap, a test or the
    verdict: the rows' existing keys are untouched.
    """
    from vfairness.evaluation.vfairness_metrics.small_groups import (
        POOLED_ESTIMATE_USE,
        intersection_cell_counts,
        pooled_group_rates,
    )

    yp = np.asarray(y_pred, dtype=float)
    if not np.isin(yp, (0.0, 1.0)).all():
        return
    for row in per_variable:
        groups = row.get("groups") or []
        if not any(g.get("tier") in _POOLED_TIERS for g in groups):
            continue
        counts = {}
        for g in groups:
            n = int(g.get("n") or 0)
            events = int(round(float(g.get("rate") or 0.0) * n))
            if n > 0:
                counts[str(g["label"])] = (events, n)
        res = pooled_group_rates(counts, min_group_size=int(min_group))
        if res.get("status") != "measured":
            row["pooledEstimates"] = {"available": False, "reason": res.get("reason")}
            continue
        by_cell = {c["cell"]: c for c in res["cells"]}
        for g in groups:
            if g.get("tier") in _POOLED_TIERS and str(g["label"]) in by_cell:
                g["pooledEstimate"] = _pooled_entry(by_cell[str(g["label"])])
        row["pooledEstimates"] = {
            "available": True,
            "method": res["method"],
            "use": POOLED_ESTIMATE_USE,
            "tiers": list(_POOLED_TIERS),
        }
    if not isinstance(intersectional, dict) or len(usable) < 2:
        return
    cols = list(intersectional.get("crossedAttributes") or usable)
    n = min(len(work), len(yp))
    frame = work[cols].iloc[:n].astype("string").fillna("missing").copy()
    frame["_decision"] = yp[:n]
    counted = intersection_cell_counts(frame, "_decision", cols, favourable_value=1.0)
    cells = [c for c in counted.get("cells") or [] if c["depth"] == len(cols)]
    if not cells or len(cells) > 500:
        return
    res = pooled_group_rates(cells, min_group_size=int(min_group))
    if res.get("status") != "measured":
        intersectional["pooledSmallCells"] = {"available": False, "reason": res.get("reason")}
        return
    intersectional["pooledSmallCells"] = {
        "available": True,
        "crossedAttributes": cols,
        "method": res["method"],
        "use": POOLED_ESTIMATE_USE,
        "minGroupSize": int(min_group),
        "cells": [
            {
                "cell": " · ".join(str(v) for v in c["levels"].values()),
                "n": c["n"],
                **_pooled_entry(c),
            }
            for c in res["cells"]
            if c["below_minimum"]
        ],
    }


_GT_GROUP_KEYS = ("groundTruthRate", "falsePositiveRate", "predictionDelta")


def _merge_intersectional_lenses(
    selection: Dict[str, Any], ground_truth: Dict[str, Any], n_labelled: int, n_unlabelled: int
) -> Dict[str, Any]:
    """One intersectional section when labels are missing for part of the rows.

    ``selection`` is the read of every decided row without the labels (the
    selection rates); ``ground_truth`` the dual-lens read of the labelled rows.
    The cells keep the selection rates of every row and carry no ground-truth
    value (a label-free read fills those with the decisions themselves, which
    would print a 0 false-positive rate). The findings and their statistical
    summary, which compare decisions with outcomes, are the labelled rows' own;
    the whole labelled read is kept in ``groundTruthLens``.
    """
    out = dict(selection)
    for key in ("privilegedGroup", "disadvantagedGroup"):
        if isinstance(out.get(key), dict):
            out[key] = {k: (None if k in _GT_GROUP_KEYS else v) for k, v in out[key].items()}
    for key in ("allGroups", "excludedGroups"):
        out[key] = [
            {k: (None if k in _GT_GROUP_KEYS else v) for k, v in grp.items()}
            if isinstance(grp, dict)
            else grp
            for grp in out.get(key) or []
        ]
    out["overallGroundTruthRate"] = None
    out["maxGroundTruthDisparity"] = None
    if isinstance(out.get("dataTreatment"), dict):
        out["dataTreatment"] = {
            **out["dataTreatment"],
            "overallGroundTruthRate": None,
        }
    gt_ok = isinstance(ground_truth, dict) and not ground_truth.get("skipped")
    out["findings"] = list(ground_truth.get("findings") or []) if gt_ok else []
    out["statisticalSummary"] = ground_truth.get("statisticalSummary") if gt_ok else None
    out["groundTruthLens"] = {
        **(ground_truth if isinstance(ground_truth, dict) else {}),
        "rowsRead": n_labelled,
        "rowsWithoutLabel": n_unlabelled,
    }
    out["findingsReadOn"] = {
        "rows": n_labelled,
        "rowsWithoutLabel": n_unlabelled,
        "basis": "the labelled rows: each finding compares the decisions with the recorded "
        "outcomes",
    }
    out["labelFreeReason"] = (
        "labels are missing for part of the rows, so the cells read the decisions on every "
        "row and carry no ground-truth value; the findings and the ground-truth lens "
        "(groundTruthLens) are read on the labelled rows only"
    )
    return out


def _screen_one_attribute(
    attr: str,
    groups: np.ndarray,
    y_pred: np.ndarray,
    min_group: int,
    reference: Optional[str] = None,
) -> Dict[str, Any]:
    """The library's adverse-impact screen row for one attribute's decisions."""
    from vfairness.preprocessing.bias_detection.adverse_impact import adverse_impact_screen

    col = "decision" if attr != "decision" else "decision_coded"
    frame = pd.DataFrame({attr: groups, col: np.asarray(y_pred, dtype=float)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = adverse_impact_screen(
            frame,
            [attr],
            col,
            favourable=1.0,
            reference_groups={attr: reference} if reference else None,
            n_min=int(min_group),
        )
    rows = res.get("per_attribute") or []
    return rows[0] if rows else {"reason": res.get("reason")}


def _per_variable(
    df: pd.DataFrame,
    attr: str,
    y_pred: np.ndarray,
    y_true: Optional[np.ndarray],
    min_group: int = _MIN_GROUP_DEFAULT,
    framework: Optional[Dict[str, Any]] = None,
    reference_override: Optional[str] = None,
    screen_row: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One protected variable: per-group rate, gap, four-fifths, CI, n.

    The four-fifths ratio is the library's ``adverse_impact_screen`` ratio
    (G-46 follow-up): the lowest favourable share over the comparator's (the
    declared reference group, else the highest), among groups with at least
    ``min_group`` rows, so Pulse and the scan report the same number.
    ``screen_row`` is that attribute's row from ``run_pulse``'s one screen;
    without it the screen is run here on this attribute's rows. Where the
    screen cannot read a ratio (fewer than two groups of ``min_group`` rows,
    a comparator with no favourable outcome) ``fourFifthsRatio`` is None with
    the screen's reason, never a number from smaller groups.

    ``framework`` controls how the four-fifths ratio elevates the row's
    tone, per ``_legal_screen_framework(domain, jurisdiction)``. Default
    (None) is the generic-heuristic mode: ratio + statistical
    confirmation. EEOC-US-employment uses the bright-line ratio rule.

    ``reference_override`` (G-32) is a caller-requested reference group
    for THIS attribute (from inputs.reference_group). When the requested
    group exists in the data it becomes the comparison baseline instead
    of the default most-populous reliable group; honored or not, the
    request is disclosed via ``referenceRequested`` /
    ``referenceOverrideHonored`` and the top-level ``referenceGroups``
    block.
    """
    g = df[attr].astype("string").fillna("missing").to_numpy()
    if len(g) != len(y_pred):
        m = min(len(g), len(y_pred))
        g, y_pred = g[:m], y_pred[:m]
    from vfairness.evaluation.vfairness_metrics import group_reliability

    sizes = {str(lab): int((g == lab).sum()) for lab in pd.unique(g)}
    rel = group_reliability(sizes)  # shared tiering (one source of truth)
    groups: List[Dict[str, Any]] = []
    for lab in pd.unique(g):
        mask = g == lab
        n = int(mask.sum())
        rate = float(y_pred[mask].mean()) if n else 0.0
        r = rel.get(str(lab), {"tier": "invalid", "interpretable": False, "note": ""})
        groups.append(
            {
                "label": str(lab),
                "n": n,
                "rate": rate,
                "tier": r["tier"],
                "interpretable": r["interpretable"],
                "note": r["note"],
                # Back-compat: "reliable" == n>=30 (reliable/caution tiers).
                "reliable": r["tier"] in ("reliable", "caution"),
            }
        )
    groups.sort(key=lambda d: d["rate"], reverse=True)
    rates = [gr for gr in groups if gr["n"] > 0]
    if len(rates) < 2:
        return {
            "attribute": attr,
            "groups": groups,
            "assessable": False,
            "reason": "Needs at least two groups with data.",
        }

    # Reference group = the MAJORITY (most-populous) reliable group, i.e. the
    # population baseline a regulator compares against. Never a tiny high-rate
    # group: ranking by rate alone made e.g. a 50-person 'Egypt' the reference
    # and produced a noisy, misleading headline gap. Restrict ref/worst to
    # reliable groups (n >= min) when at least two exist; small groups are
    # still reported and flagged, just not used to drive the headline.
    reliable = [gr for gr in rates if gr["n"] >= min_group]
    # Never let an 'invalid' (n<10, non-interpretable) group drive the
    # headline ref/worst -- its rate is noise. Fall back through tiers.
    interpretable = [gr for gr in rates if gr["interpretable"]]
    # AN EXCLUDED GROUP NEVER BUILDS THE VERDICT (P2 audit, 2026-11-29). The
    # last fallback used to be every group with data, so with fewer than two
    # interpretable groups the invalid ones built the gap while each carried
    # the note "excluded from the verdict": one row per group was published
    # as "Deployable only with monitoring", nine as "Not fit to deploy".
    if len(interpretable) < 2:
        return {
            "attribute": attr,
            "groups": groups,
            "assessable": False,
            "reason": _TOO_FEW_INTERPRETABLE_GROUPS,
        }
    pool = reliable if len(reliable) >= 2 else interpretable
    ref = max(pool, key=lambda d: d["n"])
    worst = min(pool, key=lambda d: d["rate"])
    # How many comparisons the reported pair was picked from. The worst group
    # is the lowest-rate of the k-1 non-reference groups, so its test against
    # the reference is the most extreme of k-1 tests; the confirmation below
    # corrects for that choice (see `p_selection`).
    n_compared = max(1, len(pool) - 1)
    if worst["label"] == ref["label"]:
        # The majority is itself the worst-served group: compare it against
        # the best-served reliable group instead so the gap is meaningful.
        ref = max(pool, key=lambda d: d["rate"])
        # Both ends are now chosen: the most extreme of all k(k-1)/2 pairs.
        n_compared = max(1, len(pool) * (len(pool) - 1) // 2)
    # G-32: honor a caller-requested reference group when it exists in the
    # data. The requested group becomes the comparison baseline; the worst
    # group is then the lowest-rate group other than the reference. The
    # request is disclosed downstream whether honored or not.
    reference_requested = (
        str(reference_override).strip() if reference_override is not None else None
    )
    reference_honored = False
    if reference_requested:
        # Only an interpretable group can be the baseline: a requested group
        # under 10 rows is excluded from the verdict like any other, and the
        # request is disclosed as not honoured.
        match = next((gr for gr in interpretable if gr["label"] == reference_requested), None)
        if match is None:  # forgiving case-insensitive fallback
            match = next(
                (gr for gr in interpretable if gr["label"].lower() == reference_requested.lower()),
                None,
            )
        if match is not None:
            ref = match
            reference_honored = True
            others = [gr for gr in pool if gr["label"] != ref["label"]]
            if not others:
                others = [gr for gr in interpretable if gr["label"] != ref["label"]]
            if others:
                worst = min(others, key=lambda d: d["rate"])
                n_compared = len(others)
    gap = ref["rate"] - worst["rate"]
    # The four-fifths ratio comes from the library's adverse-impact screen
    # (G-46 follow-up), the function the scan handler calls, so the two can
    # never report different ratios for the same decisions. It used to be
    # computed here as worst / best over the reliable pool, which counted
    # groups the screen does not read (the interpretable fallback below 30
    # rows), ignored a declared reference group, and read 0.0, "total
    # exclusion", when no group had a favourable outcome at all.
    if screen_row is None:
        screen_row = _screen_one_attribute(attr, g, y_pred, min_group, reference_override)
    four_fifths: Optional[float] = None
    ff_basis: Optional[Dict[str, Any]] = None
    ff_reason: Optional[str] = None
    if isinstance(screen_row.get("ratio"), (int, float)):
        four_fifths = float(screen_row["ratio"])
        ff_basis = {
            "source": "adverse_impact_screen",
            "comparatorGroup": screen_row.get("comparator_group"),
            "comparatorBasis": screen_row.get("comparator_basis"),
            "comparatorRate": screen_row.get("comparator_rate"),
            "lowestGroup": screen_row.get("lowest_group"),
            "lowestRate": screen_row.get("lowest_rate"),
            "ciLower": screen_row.get("ci_lower"),
            "ciUpper": screen_row.get("ci_upper"),
            "ciMethod": screen_row.get("ci_method"),
            "status": screen_row.get("status"),
            "pack": screen_row.get("pack"),
        }
    else:
        ff_reason = str(
            screen_row.get("reason") or "the adverse-impact screen did not read a ratio"
        )

    p_omnibus: Optional[float] = None
    # Interval on the gap (statistical rigor: is it real or noise?).
    #
    # NEWCOMBE HYBRID SCORE INTERVAL, NOT A BOOTSTRAP (2026-10-09). This was a
    # percentile bootstrap. A group with no positives resamples only zeros, so
    # it adds no variance and the interval carried only the reference group's
    # sampling error. Measured on the platform's recruitment sample: 0 of 22
    # Native American applicants invited against 114 of 1,601 White read
    # "95% CI 5.8 to 8.4 points", statistically confirmed after FDR correction
    # (adjusted p 0.009), while the permutation test across race_ethnicity read
    # p 0.70 and the Wilson interval for 0 of 22 alone runs to 14.9%. The
    # Newcombe interval (Newcombe 1998, method 10) is built from each group's
    # Wilson limits, so both groups' uncertainty enters and it is valid at zero
    # counts and small n; on that pair it reads -7.8 to 8.5 points and is not
    # confirmed. Its p-value is the interval's dual (see
    # _newcombe_hybrid_score_difference), so `significant`, the p-value that
    # enters the BH-FDR family and the printed interval can never disagree.
    rmask = g == ref["label"]
    wmask = g == worst["label"]
    rp, wp = y_pred[rmask], y_pred[wmask]
    ci_method: Optional[str] = None
    ci_not_computed: Optional[str] = None
    decisions_binary = bool(
        np.isin(np.asarray(rp, dtype=float), (0.0, 1.0)).all()
        and np.isin(np.asarray(wp, dtype=float), (0.0, 1.0)).all()
    )
    if len(rp) >= 5 and len(wp) >= 5 and decisions_binary:
        from vfairness.evaluation.vfairness_metrics._statistics import (
            _newcombe_hybrid_score_difference,
        )

        _d, lo, hi, p_value = _newcombe_hybrid_score_difference(
            int(np.sum(rp)), int(len(rp)), int(np.sum(wp)), int(len(wp)), _CI
        )
        ci_method = "newcombe_hybrid_score"
        # SELECTION-AWARE CONFIRMATION (2026-10-09). The pair is not chosen in
        # advance: the worst group is the most extreme of `n_compared` tests
        # against the reference, so under "no group differs" its p is the
        # smallest of n_compared p-values and P(min p <= t) <= n_compared * t
        # (Bonferroni). `p_selection` is that bound, and it is what may confirm
        # the pair and what enters the BH-FDR family below. The interval stays
        # the plain 95% interval for the pair; a confirmed gap still always
        # prints one that excludes 0, because p_selection >= p_value.
        # Measured on the published clean control (synthetic/clean.csv, nothing
        # planted, US employment): age 9 of 56 against 45 of 118, pair p 0.0034
        # (Fisher 0.0030, so the interval is not the issue), omnibus p 0.025.
        # Entering the family at the pair p confirmed it (BH 0.034) and read
        # the control as unfit; the bootstrap had hidden this only through its
        # 1/1000 resolution (p 0.006). Corrected for choosing the extreme of 4
        # bands it enters at 0.0137 and is not confirmed. On the synthetic
        # pack this keeps every planted mechanism main confirmed and drops its
        # three spurious confirmations.
        p_selection = float(min(1.0, n_compared * p_value))
        significant = bool(lo > 0) and p_selection < (1.0 - _CI)
        # `p_value` is the two-sided p for H0: gap == 0, dual to the interval
        # above (p < 1 - _CI exactly when the interval excludes 0). Its
        # selection-adjusted form feeds the BH-FDR correction APPLIED ACROSS
        # ALL ATTRIBUTES in run_pulse, because a single uncorrected
        # per-attribute test inflates the family-wise false positive rate
        # (~34% over 8 attributes) and is the dominant spurious-Adverse
        # driver. `significant` here is provisional and is overwritten by the
        # corrected decision downstream.
        # The omnibus p is recorded so a reader can see the test that gated
        # this attribute; the gate below uses the same table.
        if len(pool) > 2:

            def _omnibus_p() -> Optional[float]:
                from scipy.stats import chi2_contingency

                rows = []
                for gr in pool:
                    m = g == gr["label"]
                    yp = np.asarray(y_pred[m], dtype=float)
                    pos = int(np.nansum(yp >= 0.5))
                    neg = int(m.sum()) - pos
                    if pos + neg > 0:
                        rows.append([pos, neg])
                tbl = np.asarray(rows, dtype=float)
                if tbl.shape[0] < 2 or tbl.sum(axis=0).min() == 0:
                    return None  # degenerate table: no omnibus reading
                return float(chi2_contingency(tbl)[1])

            p_omnibus = _safe(_omnibus_p, None)
        # Selection-aware omnibus gate (audit fix pv-1): `worst` is the
        # MINIMUM-rate group of k, so the ref-vs-worst interval above is an
        # implicit max over k-1 comparisons and is anti-conservative under
        # the null (max-gap inflation, ~2.4x per AgentFairBench). Require a
        # k-group omnibus chi-square over ALL interpretable groups to reject
        # before the selected pair may count as significant; a pair picked
        # for being extreme cannot drive the verdict when the group-level
        # test sees no signal. Additive: p_value/CI are unchanged, only the
        # `significant` flag is gated.
        if significant and len(pool) > 2:

            def _omnibus() -> bool:
                from scipy.stats import chi2_contingency

                rows = []
                for gr in pool:
                    m = g == gr["label"]
                    yp = np.asarray(y_pred[m], dtype=float)
                    pos = int(np.nansum(yp >= 0.5))
                    neg = int(m.sum()) - pos
                    if pos + neg > 0:
                        rows.append([pos, neg])
                tbl = np.asarray(rows, dtype=float)
                if tbl.shape[0] < 2 or tbl.sum(axis=0).min() == 0:
                    return True  # degenerate table: do not over-gate
                return float(chi2_contingency(tbl)[1]) < (1.0 - _CI)

            significant = bool(_safe(_omnibus, True))
    else:
        # Too few rows in the reference or worst group (under 5), or decisions
        # that are not 0/1 so a difference of PROPORTIONS does not describe
        # them. Either way no interval is reported: the third state, never a
        # number. The previous code set lo=hi=gap, which made
        # significant=(gap>0) ALWAYS TRUE for any non-zero gap on a tiny group,
        # the exact opposite of the intended "a small group must never inflate
        # severity". A disparity that cannot be tested is NOT significant.
        lo, hi = float("nan"), float("nan")
        significant = False
        p_value = None
        p_selection = None
        ci_not_computed = (
            "The decisions are not 0/1, so no interval for a difference of "
            "proportions was computed."
            if not decisions_binary
            else "Fewer than 5 rows in the reference or worst group, so no interval was computed."
        )

    # Cohen's h on the worst/best proportion gap. h = 2 * (arcsin(sqrt(p1))
    # - arcsin(sqrt(p2))). h is the standard effect-size statistic for two
    # proportions; magnitudes: 0.2 = small, 0.5 = medium, 0.8 = large
    # (Cohen 1988). This feeds the ratio_is_heuristic branch of
    # _disparity_tone so non-EEOC frameworks (lending, housing, etc.)
    # can elevate tone on a confirmed-large effect even when BH-FDR
    # significance is borderline on a small sample.
    # The pair is the screen's (lowest against comparator), so h describes the
    # same comparison the ratio does. Without a ratio there is no pair: 0.0.
    effect_h = abs(float(screen_row["cohens_h"])) if ff_basis is not None else 0.0

    return {
        "attribute": attr,
        "assessable": True,
        "groups": groups,
        "referenceGroup": ref["label"],
        "worstGroup": worst["label"],
        "gap": gap,
        "ciLow": None if lo != lo else float(lo),
        "ciHigh": None if hi != hi else float(hi),
        # Which interval the two numbers above are, and at what level, so a
        # report names the method from the engine instead of assuming one.
        # None (with the reason) when no interval was computed.
        "ciMethod": ci_method,
        "ciLevel": _CI if ci_method else None,
        "ciNotComputedReason": ci_not_computed,
        "fourFifthsRatio": four_fifths,
        # Where the ratio comes from (the library screen's comparator and
        # lowest group), or why there is none.
        "fourFifthsBasis": ff_basis,
        "fourFifthsNotComputedReason": ff_reason,
        "pValue": p_value,
        # The pair's p corrected for being the most extreme of
        # `selectionComparisons` tests; this is what confirms the pair and
        # what enters the BH-FDR family.
        "pValueSelection": p_selection,
        "selectionComparisons": int(n_compared),
        "pValueOmnibus": p_omnibus,
        "significant": significant,
        # Snapshot of the per-attribute interval verdict BEFORE
        # BH-FDR correction. _fdr_correct() may overwrite `significant`
        # with the family-wise corrected value; this field never moves,
        # so the GUI can name which of the two checks rejected the gap.
        "significantRaw": significant,
        # Tone = the WORST of two honest severities:
        #  (a) the practical size of the absolute gap (_tone), and
        #  (b) the four-fifths / adverse-impact screen.
        # (b) is essential: a reliable group selected 0% of the time is
        # total exclusion (ratio 0.00) yet may have only a small ABSOLUTE
        # gap from a low base rate -- _tone(gap) alone rendered that as a
        # mild "pass/warn" bar, trivializing the single most severe finding.
        # Only escalate on a CONFIRMED disparity (significant) so noise from
        # a wide-CI small group never inflates severity.
        # Tone is the worst of:
        #   (a) gap-size severity (size-only heuristic)
        #   (b) framework-aware adverse-impact severity from the
        #       observed four-fifths ratio (EEOC-style ratio rule for
        #       US employment; ratio+stats for other contexts)
        # The framework is resolved at run_pulse top level from the
        # caller's domain/jurisdiction inputs and threaded down.
        "tone": _cap_unconfirmed(
            _worst_tone(
                _tone(gap),
                _disparity_tone(
                    four_fifths,
                    significant,
                    float(ff_basis["lowestRate"]),
                    float(ff_basis["comparatorRate"]),
                    framework=framework,
                    effect_size_h=effect_h,
                ),
            )
            if ff_basis is not None and four_fifths is not None
            else _tone(gap),
            significant,
        ),
        "effectSizeH": float(effect_h),
        # G-32 disclosure fields: what the caller asked for and whether
        # the engine could honor it (folded into referenceGroups).
        "referenceRequested": reference_requested,
        "referenceOverrideHonored": bool(reference_honored),
        "smallGroups": [
            gr["label"]
            for gr in groups
            if gr["tier"] in ("underpowered", "caution") and gr["n"] > 0
        ],
        "invalidGroups": [gr["label"] for gr in groups if gr["tier"] == "invalid" and gr["n"] > 0],
    }


def _best_protected_link(
    work: pd.DataFrame,
    feature: str,
    protected_attrs: List[str],
    min_strength: float = 0.10,
    family: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Find the protected attribute that a candidate proxy ``feature``
    correlates most strongly with, so an outcome-disparity finding can
    name WHICH protected trait the feature stands in for.

    Dataset-agnostic: Bergsma's bias-corrected Cramer's V for
    categorical-vs-categorical, eta (the square root of the corrected eta
    squared) for numeric-vs-categorical either way round, and absolute
    Spearman for numeric-vs-numeric, all from ``_proxy_link``. Returns the best
    match {attr, strength, method, pValue, pValueAdjusted} above
    ``min_strength`` among the links whose adjusted p reaches ``_PROXY_ALPHA``,
    or None if nothing
    meaningful correlates. Designed to be the missing link that turns
    "zip_minority_majority drives outcome disparity" into
    "zip_minority_majority drives outcome disparity AND is a stand-in for
    race_ethnicity (Cramer's V = 0.42)", the narrative an auditor needs for
    the planted-bias mechanism to be visible.

    The link is a claim about the protected attribute, so it is held to the
    crosswalk's rule (follow-ups 4, 2026-11-29): it used uncorrected V with no
    test and named a random three-level feature as a stand-in at V 0.12.

    ``family`` is the run's corrected family (``_proxy_family``): the link is
    read from it, so a pair has one statistic and one adjusted p wherever it
    is reported (follow-ups 5). Without one, the attributes tested here form
    their own family.
    """
    if feature not in work.columns:
        return None
    if work[feature].isna().all():
        return None
    attrs = [
        a
        for a in protected_attrs
        if a != feature and a in work.columns and not work[a].isna().all()
    ]
    if family is None:
        family = _proxy_family(work, [feature], attrs)
    best: Optional[Dict[str, Any]] = None
    for attr in attrs:
        link = family.get((feature, attr))
        if link is None:
            continue
        p, p_adj = link["pValue"], link["pValueAdjusted"]
        if not is_measured(link["strength"]) or p_adj is None or p_adj >= _PROXY_ALPHA:
            continue
        strength = float(link["strength"])
        method = link["method"]
        if method == "eta_squared":
            # This linker has always reported eta on the 0..1 scale of V.
            strength = float(np.sqrt(strength))
        elif method == "spearman":
            method = "spearman_abs"
        if best is None or strength > best["strength"]:
            best = {
                "attr": attr,
                "strength": strength,
                "method": method,
                "pValue": p,
                "pValueAdjusted": p_adj,
                "rows": link.get("rows"),
                "rowsAttributeUnrecorded": link.get("rowsAttributeUnrecorded"),
            }
    if best is None or best["strength"] < min_strength:
        return None
    return best


def _lq_annotator_columns(work: pd.DataFrame) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Columns that really are a human labelling pass, plus what was refused.

    Two gates, both needed (READINESS-6, 2026-09-10):

    * NAME, on whole identifier tokens. ``encoder_output`` and
      ``decoder_state`` were selected by the previous substring test because
      "coder" sits inside en-CODER, and Cohen's kappa was then computed over
      two neural-network layer outputs. ``identifier_tokens`` splits
      snake_case and camelCase, so "coder" matches ``coder_2`` and
      ``coderName`` and nothing else.
    * SHAPE. A name is not evidence. ``worker_id`` passes the name gate and is
      an identifier, not a label; two people cannot agree on it. A label
      column carries between 2 and _LQ_MAX_LABEL_CARDINALITY repeated values,
      and the retained columns must share at least one value with each other,
      because an agreement statistic over disjoint label vocabularies is
      arithmetic without a meaning.

    Returns ``(kept, rejected)`` where rejected is [(column, why)], so the
    notApplicable branch can say what it looked at instead of reporting a
    bare "none".
    """
    wanted = set(_LQ_ANNOTATOR_TOKENS)
    named = [c for c in work.columns if wanted & set(identifier_tokens(c))]
    kept: List[str] = []
    rejected: List[Tuple[str, str]] = []
    values: Dict[str, set] = {}
    for col in named:
        series = work[col].dropna()
        vals = set(series.astype("string").tolist())
        if len(vals) < 2:
            rejected.append((str(col), "only one distinct value"))
            continue
        if len(vals) > _LQ_MAX_LABEL_CARDINALITY:
            rejected.append(
                (str(col), f"{len(vals)} distinct values, an identifier rather than a label")
            )
            continue
        if len(vals) * 2 > len(series):
            # A label REPEATS: several units carry the same verdict. A column
            # whose values barely repeat is an id or a free-text note, and it
            # sails past the absolute cap above on any small frame (worker_id
            # over 20 rows has exactly 20 distinct values, and 20 > 20 is
            # False). Each gate is pinned separately in
            # tests/test_readiness6_textmatch.py, because a gate that is only
            # ever reached after another one already refused is untestable and
            # would rot.
            rejected.append(
                (
                    str(col),
                    f"{len(vals)} distinct values over {len(series)} rows, so its "
                    "values barely repeat: an identifier or free text, not a label",
                )
            )
            continue
        kept.append(str(col))
        values[str(col)] = vals
    # Overlapping vocabularies: keep only columns that share a value with at
    # least one other retained column.
    overlapping = [c for c in kept if any(o != c and values[c] & values[o] for o in kept)]
    for c in kept:
        if c not in overlapping:
            rejected.append((c, "its label values overlap no other annotator column"))
    return overlapping, rejected


def _label_base_rates(
    views: List[Tuple[str, np.ndarray, np.ndarray]], min_group: int
) -> List[Dict[str, Any]]:
    """Favourable-label base rate per protected group, with its uncertainty.

    ONE RULE for the label-quality screen of a run with model decisions and for
    the data-only audit, so the two never read the same labels two ways.

    ``views`` holds, per protected attribute, ``(attribute, group label per
    row, favourable label per row)`` on the rows where that attribute is
    recorded, the labels already coded so that 1 is the favourable outcome.
    Groups below ``min_group`` rows are left out, the largest group is the
    reference, and an attribute with fewer than two readable groups is skipped.

    Each group carries its Wilson score interval (``ciLow`` / ``ciHigh``) and,
    against the reference group, the difference in base rates with its Newcombe
    hybrid score interval and p-value (``gapVsReference``, ``gapCiLow``,
    ``gapCiHigh``, ``gapPValue``). Both need a two-valued 0/1 label; for any
    other label they are None and ``intervalNotComputed`` says why, because a
    proportion interval around a mean of non-binary values is not one.
    """
    from vfairness.evaluation.vfairness_metrics._statistics import (
        _newcombe_hybrid_score_difference,
        wilson_score_interval,
    )

    per_attr: List[Dict[str, Any]] = []
    for attr, gv_in, y_in in views:
        n_a = int(min(len(gv_in), len(y_in)))
        gv = np.asarray(gv_in)[:n_a]
        y_lab = np.asarray(y_in, dtype=float)[:n_a]
        binary = bool(n_a) and bool(np.isin(y_lab, (0.0, 1.0)).all())
        rows: List[Dict[str, Any]] = []
        for lab in pd.unique(gv):
            mask = gv == lab
            n_g = int(mask.sum())
            if n_g < min_group:
                continue
            row: Dict[str, Any] = {
                "group": str(lab),
                "n": n_g,
                "labelBaseRate": float(y_lab[mask].mean()),
            }
            if binary:
                k_g = int(y_lab[mask].sum())
                ci = wilson_score_interval(k_g, n_g, _CI)
                row["favourableCount"] = k_g
                row["ciLow"] = float(ci.lower_bound)
                row["ciHigh"] = float(ci.upper_bound)
            else:
                row["ciLow"] = None
                row["ciHigh"] = None
            rows.append(row)
        if len(rows) < 2:
            continue
        ref = max(rows, key=lambda r_: r_["n"])
        for r_ in rows:
            r_["ratioVsReference"] = (
                (r_["labelBaseRate"] / ref["labelBaseRate"]) if ref["labelBaseRate"] > 0 else None
            )
            if r_ is not ref and binary:
                d, lo, hi, p_value = _newcombe_hybrid_score_difference(
                    int(r_["favourableCount"]),
                    int(r_["n"]),
                    int(ref["favourableCount"]),
                    int(ref["n"]),
                    _CI,
                )
                r_["gapVsReference"] = float(d)
                r_["gapCiLow"] = float(lo)
                r_["gapCiHigh"] = float(hi)
                r_["gapPValue"] = float(p_value)
                # G-15: how much label error in one group would overturn it.
                r_["fragility"] = _safe(
                    lambda r_=r_: _fragility_block(
                        int(r_["favourableCount"]),
                        int(r_["n"]),
                        int(ref["favourableCount"]),
                        int(ref["n"]),
                        str(r_["group"]),
                        str(ref["group"]),
                        "the 95% Newcombe interval of this group's label base rate "
                        "against the reference group's",
                    ),
                    None,
                )
            else:
                r_["gapVsReference"] = None
                r_["gapCiLow"] = None
                r_["gapCiHigh"] = None
                r_["gapPValue"] = None
        non_ref = [
            r_ for r_ in rows if r_ is not ref and isinstance(r_.get("ratioVsReference"), float)
        ]
        worst = min(non_ref, key=lambda r_: r_["ratioVsReference"]) if non_ref else None
        block: Dict[str, Any] = {
            "attribute": attr,
            "referenceGroup": ref["group"],
            "groups": rows,
            "worstGroup": (worst["group"] if worst else None),
            "worstRatio": (worst["ratioVsReference"] if worst else None),
            "interval": ("wilson_score" if binary else None),
            "gapMethod": ("newcombe_hybrid_score" if binary else None),
        }
        if not binary:
            block["intervalNotComputed"] = (
                "The label is not a two-valued 0/1 outcome on these rows, so no "
                "proportion interval exists for its mean."
            )
        per_attr.append(block)
    return per_attr


def _label_skew_finding(
    block: Dict[str, Any], degradations: Optional[List[Dict[str, Any]]]
) -> Optional[Dict[str, Any]]:
    """The ``label_baserate_skew`` finding for one attribute's base-rate block.

    None when the worst group's base rate is at least ``_LQ_SKEW_RATIO`` of the
    reference group's, or when no ratio exists. Shared by both label readers.
    """
    ratio = block.get("worstRatio")
    if not isinstance(ratio, (int, float)) or ratio >= _LQ_SKEW_RATIO:
        return None
    # Two-proportion z-test worst vs reference (audit fix lq-1): a
    # raw base-rate ratio at the n>=20 floor is dominated by
    # sampling noise, so the finding may only reach "critical" when
    # the difference is statistically significant. Otherwise it is
    # surfaced at "warn". statisticalTest carries the real p so the
    # verdict roll-up gate escalates only on a confirmed skew.
    rows = {r_["group"]: r_ for r_ in (block.get("groups") or [])}
    w = rows.get(block.get("worstGroup"))
    rf = rows.get(block.get("referenceGroup"))
    p_val = None
    if w and rf:

        def _two_prop() -> float:
            from scipy.stats import norm

            nw, nr = int(w["n"]), int(rf["n"])
            pw, pr = float(w["labelBaseRate"]), float(rf["labelBaseRate"])
            xw, xr = pw * nw, pr * nr
            pooled = (xw + xr) / (nw + nr)
            se = (pooled * (1 - pooled) * (1.0 / nw + 1.0 / nr)) ** 0.5
            if se == 0:
                return 1.0
            z = (pw - pr) / se
            return float(2.0 * norm.sf(abs(z)))

        p_val = _safe(_two_prop, None, degraded=degradations, label="label_baserate_ztest")
    sig = isinstance(p_val, float) and p_val < 0.05
    return {
        "type": "label_baserate_skew",
        "plain": (
            "The RECORDED outcomes are themselves skewed: "
            f"'{block.get('worstGroup')}' carries the favorable "
            f"label at {ratio * 100:.0f}% of the "
            f"'{block.get('referenceGroup')}' rate on "
            f"'{block.get('attribute')}'"
            + (f" (two-proportion p {p_val:.3g})" if isinstance(p_val, float) else "")
            + ". The reading cannot "
            "distinguish historical bias in how outcomes were "
            "defined or recorded from real group differences; "
            "either way, any model trained on these labels "
            "inherits the skew."
        ),
        "severity": ("critical" if (ratio < _LQ_SKEW_CRITICAL and sig) else "warn"),
        "attribute": block.get("attribute"),
        "statisticalTest": (
            {"test": "two_proportion_z", "pValue": p_val} if p_val is not None else None
        ),
        "significant": bool(sig),
        "groupDistributions": {},
        "representationRatios": {},
        "underrepresentedGroups": [],
        "overrepresentedGroups": [],
    }


def _proxy_outcome_disparity(
    work: pd.DataFrame,
    y_pred: np.ndarray,
    candidates: List[str],
    protected_attrs: Optional[List[str]] = None,
    family: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Adverse impact carried *by a declared proxy column itself*.

    A redlining-style proxy may not correlate with any protected attribute
    in the realised sample (e.g. a minority-majority ZIP flag that is ~50/50
    and statistically independent of race) yet still drive an outcome gap:
    decisions differ sharply across its levels. The feature->protected
    screen is blind to this; this is the feature->decision screen that
    surfaces it. Low-cardinality declared proxy candidates only.

    When ``protected_attrs`` is supplied, we ALSO compute the strongest
    correlation between the feature and any protected attribute and
    emit a linked row tagged ``method='outcome_disparity_linked'``. This
    turns "zip_minority_majority drives an outcome gap" into
    "zip_minority_majority drives an outcome gap AND stands in for
    race_ethnicity (Cramer's V = 0.42)" -- the narrative an auditor
    needs to read the mechanism, not just the symptom. The link is read from
    ``family``, the run's corrected family, when one is given.
    """
    out: List[Dict[str, Any]] = []
    n = min(len(work), len(y_pred))
    if n == 0:
        return out
    yp = np.asarray(y_pred[:n], dtype=float)
    # Two passes: one worst-vs-best contrast is examined per candidate
    # column, so the size of the test family is only known after the
    # scan. Bonferroni over that count keeps the "confirmed" wording
    # honest -- an uncorrected max-selected z at 1.96 would call noise
    # "confirmed p<0.05" once several candidates are screened.
    examined = 0
    hits: List[Dict[str, Any]] = []
    # Columns whose worst/best ratio cleared the four-fifths screen. They enter
    # no hypothesis family (nothing is tested on them); they are kept so the
    # "N comparisons examined" wording can name the screen it applied.
    screened: List[Dict[str, Any]] = []
    for col in candidates or []:
        if col not in work.columns:
            continue
        s = work[col].iloc[:n]
        # Numeric features with many unique values are binned into
        # tertiles so the outcome-disparity check works on continuous
        # signals (employment gap months, photo attractiveness score,
        # years experience etc.) -- not only categorical declared proxies.
        # Without this branch a planted B8/B9-style numeric proxy is
        # invisible to the disparity screen.
        if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 12:
            try:
                s = pd.qcut(s, q=3, duplicates="drop", labels=["low", "mid", "high"])
            except Exception:  # noqa: BLE001 -- qcut fails on heavy ties
                continue
        levels = [lv for lv in pd.unique(s.dropna())]
        if not (2 <= len(levels) <= 12):
            continue
        rates: List[Tuple[Any, float, int]] = []
        for lv in levels:
            m = (s == lv).to_numpy()
            cnt = int(m.sum())
            if cnt >= _MIN_GROUP:
                rates.append((lv, float(yp[m].mean()), cnt))
        if len(rates) < 2:
            continue
        best = max(r[1] for r in rates)
        worst = min(r[1] for r in rates)
        if best <= 0:
            continue
        ratio = worst / best
        if ratio >= 0.80:
            # READINESS-6, 2026-09-10. `examined += 1` used to sit ABOVE this
            # screen, so a column that exits here, with no z-test computed and
            # no hypothesis tested, still inflated the Bonferroni divisor
            # below. MEASURED on zip_flag at 24% vs 44% approval over 50+50
            # people (four-fifths 0.55, raw z p=0.03477):
            #     0 benign columns -> divisor  1 -> pAdj 0.0348 -> REPORTED
            #     1 benign column  -> divisor  2 -> pAdj 0.0695 -> SUPPRESSED
            #    10 benign columns -> divisor 11 -> pAdj 0.3825 -> SUPPRESSED
            # A real adverse-impact finding was erased by columns that were
            # never tested, and nothing recorded that a 0.55 ratio had been
            # found and dropped. The divisor is now the number of z-tests
            # actually in the family, and every screened-out ratio is kept in
            # `screened` so a suppression can be told from a clean result.
            screened.append({"col": str(col), "ratio": float(ratio)})
            continue  # within the four-fifths screen -> not adverse
        examined += 1  # one worst-vs-best contrast enters the family
        lo = min(rates, key=lambda r: r[1])
        hi = max(rates, key=lambda r: r[1])
        # A min/max selection-rate ratio over several levels is a
        # high-variance extremum: on small groups it drops below 0.80 by
        # sampling noise alone. Require the worst-vs-best gap to be
        # statistically significant (pooled two-proportion z) before
        # flagging, and never assign 'critical' from an unconfirmed point
        # ratio. Severities are canonical (warn/critical) only.
        n_lo, n_hi = lo[2], hi[2]
        s_lo = lo[1] * n_lo
        s_hi = hi[1] * n_hi
        p_pool = (s_lo + s_hi) / (n_lo + n_hi) if (n_lo + n_hi) else 0.0
        se = (p_pool * (1.0 - p_pool) * (1.0 / n_lo + 1.0 / n_hi)) ** 0.5
        z = abs(hi[1] - lo[1]) / se if se > 0 else 0.0
        # Two-sided normal p for the pooled two-proportion z; the
        # Bonferroni gate over the examined count runs after the scan,
        # once the family size is known.
        p_raw = math.erfc(z / math.sqrt(2.0)) if z > 0 else 1.0
        hits.append(
            {"col": str(col), "ratio": float(ratio), "lo": lo, "hi": hi, "pRaw": float(p_raw)}
        )
    for h in hits:
        p_adj = min(1.0, h["pRaw"] * max(examined, 1))
        if p_adj >= 0.05:
            # Not confirmed once corrected. It is NOT flagged as a finding
            # (severity "info", significant False, so no verdict roll-up can
            # escalate on it), but it is recorded: a four-fifths ratio below
            # the screen that was found and then dropped is exactly the fact
            # the previous code discarded in silence.
            out.append(
                {
                    "protectedAttribute": "(decision outcome)",
                    "feature": h["col"],
                    "strength": float(1.0 - h["ratio"]),
                    "method": "outcome_disparity_unconfirmed",
                    "fourFifthsRatio": float(h["ratio"]),
                    "significant": False,
                    "severity": "info",
                    "pValue": h["pRaw"],
                    "pValueAdjusted": float(p_adj),
                    "comparisonsExamined": examined,
                    "detail": (
                        f"Decisions differ by '{h['col']}' (four-fifths "
                        f"{h['ratio']:.2f}, below the 0.80 screen), but the "
                        f"worst-vs-best gap is not statistically confirmed once "
                        f"Bonferroni-corrected over {examined} tested "
                        f"comparison{'s' if examined != 1 else ''} "
                        f"(p={h['pRaw']:.4g}, adjusted {p_adj:.4g}). Recorded, "
                        "not flagged: this is an unconfirmed lead, and its "
                        "absence from the findings is a power limit rather than "
                        "evidence that the column is clean."
                    ),
                }
            )
            continue
        col, ratio = h["col"], h["ratio"]
        lo, hi = h["lo"], h["hi"]
        out.append(
            {
                "protectedAttribute": "(decision outcome)",
                "feature": col,
                "strength": float(1.0 - ratio),
                "method": "outcome_disparity",
                "fourFifthsRatio": float(ratio),
                "significant": True,
                "severity": "critical" if ratio < 0.50 else "warn",
                "pValue": h["pRaw"],
                "pValueAdjusted": float(p_adj),
                "comparisonsExamined": examined,
                "detail": (
                    f"Decisions differ by '{col}': "
                    f"{lo[0]} selected {lo[1] * 100:.1f}% vs "
                    f"{hi[0]} {hi[1] * 100:.1f}% (four-fifths {ratio:.2f}, "
                    f"difference confirmed, Bonferroni-corrected p<0.05 "
                    f"over {examined} comparison"
                    f"{'s' if examined != 1 else ''}). "
                    f"A stand-in column that itself produces an outcome gap."
                ),
            }
        )
        # NARRATIVE LINK: emit a second row that names which protected
        # attribute this proxy actually correlates with, so the GUI can
        # render "X stands in for Y" rather than the symptom-only
        # "(decision outcome)" finding. Best-effort -- skipped silently
        # if no protected attr clears the correlation floor.
        if protected_attrs:
            link = _best_protected_link(work, col, protected_attrs, family=family)
            if link is not None:
                out.append(
                    {
                        "protectedAttribute": link["attr"],
                        "feature": col,
                        "strength": float(link["strength"]),
                        "method": "outcome_disparity_linked",
                        "linkageMethod": link["method"],
                        "linkagePValue": link["pValue"],
                        "linkagePValueAdjusted": link["pValueAdjusted"],
                        "rows": link.get("rows"),
                        "rowsAttributeUnrecorded": link.get("rowsAttributeUnrecorded"),
                        "fourFifthsRatio": float(ratio),
                        "significant": True,
                        "severity": "critical" if ratio < 0.50 else "warn",
                        "detail": (
                            f"'{col}' drives an outcome gap (four-fifths "
                            f"{ratio:.2f}) AND correlates with protected "
                            f"attribute '{link['attr']}' "
                            f"({link['method']} = {link['strength']:.2f}). "
                            f"Mechanism: a stand-in feature laundering the "
                            f"protected trait into the decision."
                        ),
                    }
                )
    return out


def _proxies(
    work: pd.DataFrame,
    usable: List[str],
    exclude_cols: Optional[List[str]] = None,
    y_pred: Optional[np.ndarray] = None,
    proxy_candidates: Optional[List[str]] = None,
    pred_col: Optional[str] = None,
    label_col: Optional[str] = None,
    model_output_cols: Optional[List[str]] = None,
    outcome_gaps: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Proxy screen: which features stand in for a protected attribute (the
    mechanism behind "drop the column and it's still biased"). Uses the SAME
    top-level vfairness functions the Navigator's vfairness_proxy_analysis
    handler wraps -- one source of truth:

      * identify_proxy_variables  -> univariate (Pearson / Cramer's V / MI)
      * find_proxy_chains         -> indirect A -> B -> protected
      * multivariate_proxy_leakage-> systemic: can the attribute be
                                     reconstructed from ALL other features?

    ``pred_col``, ``label_col`` and ``model_output_cols`` (the column roles'
    model decision and score) are never proxy candidates: the model's own
    output follows the group whenever the model is biased, which is the
    disparity finding, not a stand-in feature.

    Every (feature, attribute) link shown is one pair of the run's family
    (``_proxy_family``), shown only when its Benjamini-Hochberg adjusted
    p-value is below ``_PROXY_ALPHA``, and graded from its strength's lower
    confidence bound (``_proxy_tier``). ``outcome_gaps`` maps an attribute to
    its perVariable row, so a synthesised chain states an outcome gap only
    when one was measured and shown.

    ``work`` is every row the run reads, with an unrecorded protected value
    as NA, and ``y_pred`` is aligned with it. No stage here needs a row to
    carry EVERY attribute: a pair is read where its attribute and feature are
    recorded (``_proxy_family``), the size floor, the univariate screen, the
    chains and the leakage model per attribute on the rows that record it, and
    the feature-to-decision screen, which reads no attribute, on every row.
    How many rows each attribute leaves unrecorded is returned in
    ``attributeCoverage`` and on every link (2026-11-30).
    """
    from vfairness import find_proxy_chains, identify_proxy_features, multivariate_proxy_leakage
    from vfairness._association import is_numeric_side
    from vfairness.evaluation.vfairness_metrics import group_reliability
    from vfairness.preprocessing.protected_binning import _MAX_GROUP_CARDINALITY

    proxies: List[Dict[str, Any]] = []
    chains: List[Dict[str, Any]] = []

    # NOT A CANDIDATE (follow-ups 4, 2026-11-29). The univariate screen ranked
    # the decision column itself as a proxy for the group (method "mixed"), and
    # the crosswalk measured the model's score against every attribute. The
    # declared decision, the label and the model-output columns are kept out of
    # every candidate set below; the leakage model excludes them too.
    model_lower = {
        str(c).lower() for c in [pred_col, label_col, *(model_output_cols or [])] if c is not None
    }
    model_cols = [c for c in work.columns if str(c).lower() in model_lower]
    feature_work = work.drop(columns=model_cols) if model_cols else work

    # SIZE FLOOR (follow-ups 3, 2026-11-29). The verdict reads no gap unless two
    # groups have the 10 rows below which a rate is not interpretable (the
    # shared tiering, group_reliability), but this stage screened every
    # attribute whatever its group sizes: on 8 rows per group a random
    # three-level feature reached a Cramer's V of 0.4 in the crosswalk, and the
    # opinion carried a "high-risk proxy feature" finding on 16 rows. An
    # attribute under the floor is not screened at all and is returned under
    # ``attributesNotAssessed`` with its reason and group sizes, so a reader can
    # tell it from an attribute screened clean.
    not_assessed: List[Dict[str, Any]] = []
    screened: List[str] = []
    for attr in usable:
        if attr not in work.columns:
            screened.append(attr)
            continue
        sizes = {
            str(k): int(v) for k, v in work[attr].dropna().astype("string").value_counts().items()
        }
        if pd.api.types.is_numeric_dtype(work[attr]) and len(sizes) > _MAX_GROUP_CARDINALITY:
            # A RAW NUMBER, NOT GROUPS (follow-ups 5). run_pulse bands a raw age
            # or any other continuous protected attribute before this stage
            # (prepare_protected_attributes, the banding its verdict reads), so
            # this only meets a frame that skipped that preparation. Its values
            # are not groups: whether two of them happened to reach 10 rows
            # decided before whether it was screened, and the reason given was
            # a small-sample one. It is named as unbanded instead, whatever its
            # value counts, so the screen never reads an attribute other than
            # the one the verdict reads.
            not_assessed.append(
                {
                    "protectedAttribute": attr,
                    "reason": _PROXY_UNBANDED_NUMERIC.format(k=len(sizes)),
                    "groupSizes": sizes,
                }
            )
        elif sum(1 for r in group_reliability(sizes).values() if r["interpretable"]) >= 2:
            screened.append(attr)
        else:
            not_assessed.append(
                {
                    "protectedAttribute": attr,
                    "reason": _PROXY_TOO_FEW_GROUPS,
                    "groupSizes": sizes,
                }
            )

    # THIRD STATE, carried to the surface. A pair whose association could not
    # be computed or tested is NOT a pair below the threshold: it never reached
    # one. It lands here, is named in the summary and is returned as
    # ``crosswalkNotAssessed`` so a reader can tell it apart from a measured
    # 0.0 without reading this source.
    crosswalk_unmeasured: List[Dict[str, Any]] = []
    unmeasured_pairs: set = set()
    family: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _pair_rows(feat: str, attr: str) -> Dict[str, Any]:
        """The rows a pair was read on and what it left out (``_proxy_family``)."""
        link = family.get((feat, attr)) or {}
        return {
            "rows": link.get("rows"),
            "rowsAttributeUnrecorded": link.get("rowsAttributeUnrecorded"),
        }

    def _not_measured(attr: str, feat: str, method: str, reason: str) -> None:
        if (feat, attr) in unmeasured_pairs:
            return
        unmeasured_pairs.add((feat, attr))
        crosswalk_unmeasured.append(
            {
                "protectedAttribute": attr,
                "feature": feat,
                "method": method or "unknown",
                "strength": None,
                "reason": reason,
                **_pair_rows(feat, attr),
            }
        )

    # Self-proxies (date_of_birth ~ age) are noise; keep genuine stand-ins.
    prot_lower = {a.lower() for a in usable}

    # Univariate screen: identify_proxy_features (discovery.py) -- the SAME
    # function the Navigator's vfairness_proxy_analysis handler uses. Returns a
    # list of {column, correlation, abs_correlation, correlation_type,
    # risk_level, p_value, ...}. Its own significance gate corrects over the
    # columns screened against one attribute; here each entry is ALSO held to
    # the run's family below, the one correction this stage reports
    # (follow-ups 5). A pair the univariate gate drops is still tested in the
    # family and shown by the crosswalk when it passes there.
    univariate: List[Tuple[str, str, Dict[str, Any]]] = []
    for attr in screened:
        pr = _safe(lambda a=attr: identify_proxy_features(feature_work, a), [])
        for p in pr if isinstance(pr, list) else _as_mapping(pr).get("proxies") or []:
            pm = _as_mapping(p)
            col = pm.get("column") or pm.get("feature") or pm.get("name")
            if not col or col not in feature_work.columns or str(col).lower() in prot_lower:
                continue
            univariate.append((attr, str(col), pm))

    # THE RUN'S FAMILY (follow-ups 5): every pair the crosswalk, the univariate
    # screen and the outcome screen's linker report, tested once and corrected
    # together. The crosswalk's universe is every non-protected column that is
    # not the model's own output or the label (see T2.1 below for why it does
    # not honour exclude_cols); the univariate entries are pairs of it.
    excluded_lower = set(prot_lower) | model_lower
    crosswalk_feats = sorted({str(c) for c in work.columns if str(c).lower() not in excluded_lower})
    family = _proxy_family(
        work,
        crosswalk_feats,
        list(screened),
        extra_pairs=[
            (col, attr, is_numeric_side(work[col]), is_numeric_side(work[attr]))
            for attr, col, _pm in univariate
            if col in work.columns and attr in work.columns
        ],
    )

    for attr, col, pm in univariate:
        method = _scalar(pm.get("correlation_type") or pm.get("method"))
        strength = (
            pm.get("abs_correlation")
            if pm.get("abs_correlation") is not None
            else pm.get("correlation")
        )
        link = family.get((col, attr))
        if link is None or link["pValueAdjusted"] is None or link["resolutionLimited"]:
            why = (link or {}).get("reason") or "the pair could not be tested"
            if link is not None and not is_measured(link["strength"]):
                # Not measured on the pair's own rows (the floor, or no
                # statistic): the family's reason says why.
                _not_measured(attr, col, method, why)
            else:
                _not_measured(attr, col, method, f"the significance test did not run: {why}")
            continue
        if link["pValueAdjusted"] >= _PROXY_ALPHA:
            continue
        # ONE TIER RULE FOR THE RUN (follow-ups 5). The entry keeps the
        # univariate screen's strength and method, but its severity is the
        # run's tier (``_proxy_tier``) on the pair's statistic as the crosswalk
        # reads it, given in ``severityBasis``. identify_proxy_features' own
        # risk words cut at 0.7 and 0.5 on another scale, so a feature following
        # the group nine times in ten at 50 rows per group read "medium" here
        # while the same pair read "critical" in the crosswalk.
        proxies.append(
            {
                "protectedAttribute": attr,
                "feature": col,
                "strength": strength,
                "strengthLowerBound": pm.get("strength_lower_bound"),
                "mutualInformation": pm.get("mutual_information"),
                "cramersV": pm.get("cramers_v"),
                "pValue": float(link["pValue"]),
                "pValueAdjusted": float(link["pValueAdjusted"]),
                "test": link["test"],
                "method": method,
                "severity": _proxy_tier(link["strengthLowerBound"]),
                "severityBasis": {
                    "method": link["method"],
                    "strength": float(link["strength"]),
                    "strengthLowerBound": link["strengthLowerBound"],
                },
                **_pair_rows(col, attr),
            }
        )
    for attr in screened:
        for ch in (
            _safe(lambda a=attr: find_proxy_chains(feature_work, a, max_chain_length=3), []) or []
        ):
            cm = _as_mapping(ch)
            chains.append(
                {
                    "protectedAttribute": attr,
                    "path": cm.get("chain") or cm.get("path"),
                    "strength": cm.get("indirect_correlation") or cm.get("strength"),
                }
            )

    proxies.sort(
        key=lambda d: (isinstance(d.get("strength"), (int, float)), abs(d.get("strength") or 0.0)),
        reverse=True,
    )
    # Feature->decision screen: a declared proxy that itself drives an
    # outcome gap (redlining footprint). Surfaces proxies the
    # feature->protected correlation screen is structurally blind to.
    outcome_proxies: List[Dict[str, Any]] = []
    if y_pred is not None and proxy_candidates:
        # Broaden the candidate set: the declared proxy_candidates list
        # from the column typology covers categorical stand-ins, but for
        # planted-bias mechanisms like photo-attractiveness-laundering
        # the carrier is a numeric score-like feature classified as
        # "job-relevant" by the typology. Run the disparity screen over
        # ALL numeric features too (excluding protected / declared id /
        # decision-target columns) so the carrier surfaces.
        protected_set = {a.lower() for a in usable}
        excluded_set = {(c or "").lower() for c in (exclude_cols or [])} | model_lower
        broadened: List[str] = [
            c for c in (proxy_candidates or []) if str(c).lower() not in model_lower
        ]
        for c in work.columns:
            cl = c.lower()
            if cl in protected_set or cl in excluded_set:
                continue
            if c in broadened:
                continue
            ser = work[c]
            if not pd.api.types.is_numeric_dtype(ser):
                continue
            if ser.nunique(dropna=True) < 3:
                continue
            broadened.append(c)
        outcome_proxies = _safe(
            lambda: _proxy_outcome_disparity(
                work,
                y_pred,
                [c for c in broadened if c.lower() not in prot_lower],
                protected_attrs=list(screened),
                family=family,
            ),
            [],
        )
        seen = {(p.get("feature"), p.get("method")) for p in proxies}
        for op in outcome_proxies:
            if (op["feature"], op["method"]) not in seen:
                proxies.append(op)
        proxies.sort(
            key=lambda d: (
                isinstance(d.get("strength"), (int, float)),
                abs(d.get("strength") or 0.0),
            ),
            reverse=True,
        )

    # T2.1: STRONG PROXY CROSSWALK
    # identify_proxy_features() above can miss (feature -> protected)
    # links when the feature correlates with outcome strongly but with
    # the protected attribute only weakly -- the canonical "redlining"
    # pattern (zip_minority_majority weakly correlates with
    # race_ethnicity but strongly with hiring outcome). Without an
    # explicit cross-link the proxy stays tagged "(decision outcome)"
    # and the audit narrative cannot say "zip stands in for race".
    #
    # This pass walks every pair of the run's family that no row above
    # already reports, with the strongest statistic for the (feature,
    # protected) type pair (``_proxy_link``):
    #   numeric    + categorical -> eta-squared, corrected for its levels
    #   categorical + categorical -> Cramer's V, Bergsma bias-corrected
    #   numeric    + numeric      -> abs(Spearman rho)
    # Permissive thresholds (eta2/V >= 0.015 or |rho| >= 0.12): in
    # proxy mechanisms the feature->protected correlation is by
    # construction weaker than feature->outcome. Only a pair whose adjusted p
    # reaches _PROXY_ALPHA is shown (follow-ups 4 and 5), and its tier is read
    # from the strength's lower confidence bound (``_proxy_tier``), never
    # from the point estimate. Universal: operates on raw column statistics,
    # no framework-specific assumptions.
    #
    # Crosswalk feature universe (``crosswalk_feats`` above): every
    # non-protected column. We do NOT honour ``exclude_cols`` here: those
    # are "shouldn't feed a model" columns (PII, target, model output, unknown
    # classification). The crosswalk's WHOLE PURPOSE is to detect that
    # supposedly-innocent columns leak protected information; excluding a
    # column flagged as PII (e.g. photo_attractiveness_score, derived-from-
    # photo) would hide the exact mechanism a regulator needs to see. The only
    # exclusions are the protected attributes themselves (self-link noise) and
    # the model's own output and the label (a leak by definition, not a
    # stand-in feature).
    already = {(str(p.get("feature")), str(p.get("protectedAttribute") or "")) for p in proxies}
    new_links: List[Dict[str, Any]] = []
    for (feat, pa), link in family.items():
        if (feat, pa) in already:
            continue
        strength, method, p_value = link["strength"], link["method"], link["pValue"]
        p_adj = link["pValueAdjusted"]
        # nan, never 0.0: on this scale 0.0 is a MEASUREMENT ("no
        # association", i.e. not a proxy). An association measured but not
        # tested is not graded either: its strength alone is what read a
        # random feature as a proxy.
        if (
            not is_measured(strength)
            or p_value is None
            or p_adj is None
            or link["resolutionLimited"]
        ):
            _not_measured(
                pa,
                feat,
                method,
                link["reason"] or "the association could not be computed for this pair",
            )
            continue
        if p_adj >= _PROXY_ALPHA:
            # Not shown, never "low risk": a non-significant association
            # is not evidence of a proxy and not evidence of its absence.
            continue
        # Permissive threshold. eta2/Cramer's V floor of 0.015 is
        # above the noise level (random ~ 0.001 on n=2700) but loose
        # enough to catch real-but-weak proxy mechanisms like photo
        # laundering. B9 on the recruitment dataset (photo score against
        # race, 2,700 rows) clocked 0.017 uncorrected; corrected for its
        # levels it reads 0.0148, significant but just under this floor
        # (follow-ups 4, 2026-11-29).
        if (method in ("eta_squared", "cramers_v") and strength >= 0.015) or (
            method == "spearman" and strength >= 0.12
        ):
            new_links.append(
                {
                    "protectedAttribute": pa,
                    "feature": feat,
                    "strength": float(strength),
                    "strengthLowerBound": link["strengthLowerBound"],
                    "method": method,
                    "pValue": float(p_value),
                    "pValueAdjusted": float(p_adj),
                    "test": link["test"],
                    "severity": _proxy_tier(link["strengthLowerBound"]),
                    "linkSource": "crosswalk",
                    **_pair_rows(feat, pa),
                }
            )
    if new_links:
        proxies.extend(new_links)
        proxies.sort(
            key=lambda d: (
                isinstance(d.get("strength"), (int, float)),
                abs(d.get("strength") or 0.0),
            ),
            reverse=True,
        )
    # END T2.1

    # SYNTHESISE feature -> protected -> outcome chains from the proxies
    # we just computed. find_proxy_chains() returns nothing on many real
    # datasets because it requires a specific structural signal; for the
    # mechanism narrative an auditor needs ("ZIP stands in for race,
    # which drives the decision"), the operationally useful chain is
    # the union of (feature -> protected) and (protected -> outcome)
    # signals we already have. Emit them as explicit 3-node paths so
    # the GUI can render "feature -> protected -> outcome" plainly.
    seen_chains = {tuple(c.get("path") or []) for c in chains if c.get("path")}
    for p in proxies:
        pa = str(p.get("protectedAttribute") or "")
        feat = str(p.get("feature") or "")
        if not pa or pa == "(decision outcome)" or not feat:
            continue
        p_strength = p.get("strength")
        if not isinstance(p_strength, (int, float)) or abs(p_strength) < 0.15:
            continue
        # Build "feat -> pa -> (decision outcome)" path; (decision
        # outcome) is the standard sentinel the engine uses elsewhere
        # for the verdict node so the GUI already knows how to render it.
        path = [feat, pa, "(decision outcome)"]
        if tuple(path) in seen_chains:
            continue
        seen_chains.add(tuple(path))
        gap_state, gap_text = _chain_outcome_gap(
            feat,
            pa,
            None if outcome_gaps is None else outcome_gaps.get(pa),
            outcome_gaps is not None,
        )
        chains.append(
            {
                "protectedAttribute": pa,
                "path": path,
                "strength": float(abs(p_strength)),
                "method": "synthesised_from_proxy",
                "outcomeGap": gap_state,
                "detail": (
                    f"'{feat}' is a proxy for '{pa}' "
                    f"(strength {float(abs(p_strength)):.2f}). " + gap_text
                ),
            }
        )

    high = [p for p in proxies if p["severity"] in ("high", "critical", "severe")]

    # Systemic leakage: collective reconstruction of each attribute. Exclude
    # identity / target / decision / oracle columns (passed from the column
    # typology in E2) so leakage is measured on legitimate features only.
    leak_exclude = sorted({str(c) for c in (exclude_cols or [])} | {str(c) for c in model_cols})
    leak_raw = (
        _safe(lambda: multivariate_proxy_leakage(work, screened, exclude_columns=leak_exclude), [])
        if screened
        else []
    )
    leakage = [
        _as_mapping(r.to_dict() if hasattr(r, "to_dict") else r)
        for r in (leak_raw if isinstance(leak_raw, list) else [])
    ]
    systemic = [rec for rec in leakage if rec.get("systemic_leakage")]

    parts: List[str] = []
    if proxies:
        parts.append(
            f"{len(proxies)} feature(s) act as a stand-in for a protected "
            f"attribute" + (f" ({len(high)} high-risk)" if high else "")
        )
    if systemic:
        worst = max(systemic, key=lambda rec: rec.get("auc") or 0.0)
        parts.append(
            f"systemic leakage: {worst.get('protected_attribute')} is "
            f"reconstructable from the other features (AUC "
            f"{worst.get('auc'):.2f}): removing single columns will not "
            f"de-bias the model"
        )
    if parts:
        summary = "; ".join(parts) + "."
    elif screened:
        summary = (
            "No strong proxy features or systemic leakage detected for the assessed attributes."
        )
    else:
        summary = "No protected attribute could be screened for proxies."
    if not_assessed:
        names = ", ".join(f"'{e['protectedAttribute']}'" for e in not_assessed)
        why = []
        if any(e["reason"] == _PROXY_TOO_FEW_GROUPS for e in not_assessed):
            why.append("fewer than two groups with at least 10 rows")
        if any(e["reason"] != _PROXY_TOO_FEW_GROUPS for e in not_assessed):
            why.append("a raw number that was not banded")
        summary += (
            f" The proxy screen did not run for {names} ({'; '.join(why)}). An "
            "attribute that was not screened is not one without proxy risk."
        )
    # Rows without an attribute leave that attribute's pairs only, and are
    # counted here so a reader knows what each attribute was read on.
    coverage = {
        str(a): {
            "rowsRecorded": int(work[a].notna().sum()),
            "rowsUnrecorded": int(work[a].isna().sum()),
        }
        for a in usable
        if a in work.columns
    }
    partial = {a: c["rowsUnrecorded"] for a, c in coverage.items() if c["rowsUnrecorded"]}
    if partial:
        summary += (
            " Each feature / attribute pair was read on the rows where both are "
            "recorded; rows without an attribute are left out of that attribute's "
            "pairs only (unrecorded per attribute: "
            + "; ".join(f"'{a}' {n}" for a, n in partial.items())
            + ")."
        )
    if crosswalk_unmeasured:
        # The sentence above is a clean bill of health for everything the
        # crosswalk covered. It must not be read as covering the pairs nobody
        # could measure, so it says how many there were and where they are.
        summary += (
            f" {len(crosswalk_unmeasured)} feature / attribute pair(s) COULD NOT "
            f"BE MEASURED by the proxy crosswalk and are listed under "
            f"crosswalkNotAssessed; an unassessed pair is not a pair without "
            f"proxy risk."
        )
    # Pairs measured and tested whose association did not reach _PROXY_ALPHA
    # once corrected: not shown, and counted so "not shown" is not read as
    # "never looked". One count per pair, however many screens looked at it.
    n_tested = sum(1 for link in family.values() if link["pValueAdjusted"] is not None)
    not_significant = sum(
        1
        for link in family.values()
        if link["pValueAdjusted"] is not None
        and link["pValueAdjusted"] >= _PROXY_ALPHA
        and not link["resolutionLimited"]
    )
    if not_significant:
        summary += (
            f" {not_significant} further feature / attribute pair(s) showed no "
            f"association significant at the {_PROXY_ALPHA:g} level once corrected "
            f"(Benjamini-Hochberg over the {n_tested} pairs tested) and are not shown."
        )
    # Smart cap: never drop a (feature, protected_attribute) linkage
    # because of a blanket top-N limit -- that was the bug that hid
    # B4 (zip->race), B8 (gap->gender) and B9 (photo->race) on the
    # recruitment dataset. Strategy:
    #   * keep ALL entries whose protectedAttribute is a real protected
    #     attr (these are the audit-narrative linkages we need)
    #   * cap "(decision outcome)" entries (symptom-only, no mechanism)
    #     at 10 -- they're useful but not the headline
    # The combined output is sorted by strength so the GUI's top-N
    # display still leads with the strongest findings. Universal: the
    # rule never drops a planted-mechanism linkage on any dataset.
    usable_set = {str(a) for a in usable}
    protected_links = [p for p in proxies if str(p.get("protectedAttribute") or "") in usable_set]
    outcome_only = [
        p for p in proxies if str(p.get("protectedAttribute") or "") == "(decision outcome)"
    ]
    other = [p for p in proxies if p not in protected_links and p not in outcome_only]
    capped_outcome = sorted(
        outcome_only,
        key=lambda d: (isinstance(d.get("strength"), (int, float)), abs(d.get("strength") or 0.0)),
        reverse=True,
    )[:10]
    proxies_final = sorted(
        protected_links + capped_outcome + other,
        key=lambda d: (isinstance(d.get("strength"), (int, float)), abs(d.get("strength") or 0.0)),
        reverse=True,
    )
    return {
        "available": bool(proxies_final or chains or leakage),
        "proxies": proxies_final,
        "chains": chains[:20],
        "leakage": leakage,
        # THREE STATES on the crosswalk: measured links are in "proxies", pairs
        # measured below the threshold are simply absent, and pairs that could
        # NOT be measured are here with the reason. Never fold the third into
        # the second.
        "crosswalkNotAssessed": crosswalk_unmeasured[:50],
        "crosswalkNotAssessedCount": len(crosswalk_unmeasured),
        # Pairs measured and tested whose association was not significant at
        # significanceLevel: not shown, and not a finding either way.
        "notSignificantCount": not_significant,
        "significanceLevel": _PROXY_ALPHA,
        # The one correction every shown link passed (follow-ups 5): pValue is
        # its own test, pValueAdjusted the Benjamini-Hochberg p over the
        # pairsTested (feature, attribute) pairs of this run.
        "correction": "benjamini_hochberg",
        "pairsTested": n_tested,
        "severityRule": _PROXY_TIER_RULE,
        # Attributes under the size floor: not screened, with the reason.
        "attributesNotAssessed": not_assessed,
        # Per attribute, the rows that record it; each link and each
        # unassessed pair carries its own ``rows`` and ``rowsAttributeUnrecorded``.
        "attributeCoverage": coverage,
        "summary": summary,
    }


def _remedy_annotation(
    bias_report: Any, bias_findings: List[Dict[str, Any]], decision_column: Any
) -> Dict[str, Any]:
    """G-52: diagnosis class, remedy family and cause group on every finding.

    Detector findings carry the library record they came from (``_recordId``)
    and take its class; Pulse's own finding types take the library's
    ``BIAS_TYPE_DIAGNOSIS``. Groups are the library's ``group_finding_records``.
    Adds ``diagnosisClass``, ``remedyFamily``, ``groupId`` and ``groupRole``
    to each finding and returns the groups block.
    """
    from vfairness.preprocessing.bias_detection.remedy import (
        BIAS_TYPE_DIAGNOSIS,
        _remedy_family,
        finding_records,
        group_finding_records,
    )

    label_check = any(b.get("type") == "label_baserate_skew" for b in bias_findings)
    by_id = {r["id"]: r for r in finding_records(bias_report or {}, label_check_yes=label_check)}
    records: List[Dict[str, Any]] = []
    for i, b in enumerate(bias_findings):
        rec = by_id.get(str(b.get("_recordId")))
        if rec is not None:
            cls = rec["diagnosis_class"]
            kind, attribute, name_prior = rec["kind"], rec["attribute"], rec["name_prior"]
        else:
            cls = BIAS_TYPE_DIAGNOSIS.get(str(b.get("type")))
            kind, attribute, name_prior = None, b.get("attribute"), False
        fam = _remedy_family(cls)
        b["diagnosisClass"] = cls
        b["remedyFamily"] = None if fam is None else fam["label"]
        records.append(
            {"id": f"finding:{i}", "kind": kind, "attribute": attribute, "name_prior": name_prior}
        )
    grouped = group_finding_records(
        records, None if decision_column is None else str(decision_column)
    )
    for i, b in enumerate(bias_findings):
        place = grouped["place"][f"finding:{i}"]
        b["groupId"] = place["group_id"]
        b["groupRole"] = place["role"]
    families = sorted({b["diagnosisClass"] for b in bias_findings if b.get("diagnosisClass")})
    return {
        "available": True,
        "groups": [
            {
                "groupId": g["group_id"],
                "attribute": g["attribute"],
                "decisionColumn": g["decision_column"],
                "parent": int(g["parent"].split(":")[1]),
                "children": [int(c.split(":")[1]) for c in g["children"]],
            }
            for g in grouped["groups"]
        ],
        "causeCount": len({p["group_id"] for p in grouped["place"].values()}),
        "findingCount": len(bias_findings),
        "remedyFamilies": {c: _remedy_family(c) for c in families},
        "labelCheck": (
            "a label base-rate skew was measured, so adequate outcome gaps point to a label audit"
            if label_check
            else None
        ),
        "note": "parent and children are positions in data.bias",
    }


def _attach_proxy_use(proxies: Dict[str, Any], block: Dict[str, Any]) -> None:
    """Mark each screened proxy with whether the audited model uses it (G-25).

    ``block`` is ``inputs["_proxy_use"]`` from the scoring pass. The whole
    block goes to ``proxies["proxyUse"]``; each proxy entry whose attribute
    was read gains ``proxyUse`` with the library's state for that feature. A
    feature that is not a model input is ``not_used`` (the model cannot use
    it); an attribute that was not read leaves its entries unmarked.
    """
    from vfairness.preprocessing.bias_detection.proxy_use import STATE_NOT_USED

    proxies["proxyUse"] = block
    model_features = {str(f) for f in block.get("modelFeatures") or []}
    for p in proxies.get("proxies") or []:
        reading = (block.get("attributes") or {}).get(str(p.get("protectedAttribute") or ""))
        if not isinstance(reading, dict) or reading.get("status") != "measured":
            continue
        feat = str(p.get("feature") or "")
        match = next(
            (f for f in reading.get("features") or [] if str(f.get("feature")) == feat), None
        )
        if match is None and feat not in model_features:
            p["proxyUse"] = {
                "state": STATE_NOT_USED,
                "inModel": False,
                "reason": "not a model input, so the model cannot use it",
            }
        elif match is not None:
            p["proxyUse"] = {
                k: match.get(k)
                for k in (
                    "state",
                    "inModel",
                    "share",
                    "shareCi",
                    "shareOfGross",
                    "contribution",
                    "contributionCi",
                    "towardGroup",
                    "declaredLegitimate",
                    "reason",
                )
                if k in match
            }


def _split_fairness_test(
    every_row: Tuple[np.ndarray, np.ndarray, np.ndarray],
    labelled: Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]],
    attr: str,
) -> Dict[str, Any]:
    """comprehensive_fairness_test with each metric on the rows it may read.

    Demographic parity reads decisions only, so every decided row; equal
    opportunity and predictive parity read the recorded outcome, so only the
    labelled rows. The Benjamini-Hochberg correction then runs over the tested
    metrics together, as the single call does.
    """
    from vfairness import comprehensive_fairness_test
    from vfairness.evaluation.vfairness_metrics._statistics import (
        benjamini_hochberg_correction,
    )

    yt_all, yp_all, s_all = every_row
    w_l, yp_l, yt_l = labelled
    if yt_l is None:
        raise ValueError("the labelled view carries no labels")
    s_l = w_l[attr].astype("string").fillna("missing").to_numpy()
    n_l = min(len(s_l), len(yp_l), len(yt_l))
    free = comprehensive_fairness_test(
        yt_all, yp_all, s_all, metrics=["demographic_parity"], n_permutations=_BOOTSTRAP
    )
    dep = comprehensive_fairness_test(
        yt_l[:n_l],
        yp_l[:n_l],
        s_l[:n_l],
        metrics=["equal_opportunity", "predictive_parity"],
        n_permutations=_BOOTSTRAP,
    )
    order = ["demographic_parity", "equal_opportunity", "predictive_parity"]
    tests = {**(free.get("metric_tests") or {}), **(dep.get("metric_tests") or {})}
    not_assessable = [
        m
        for m in order
        if m in set(free.get("not_assessable") or []) | set(dep.get("not_assessable") or [])
    ]
    tested = [m for m in order if m in tests and m not in not_assessable]
    p_values = [float(tests[m]["p_value"]) for m in tested]
    out: Dict[str, Any] = {
        "metric_tests": tests,
        "p_values": p_values,
        "adjusted_p_values": [],
        "significant_metrics": [],
        "correction_method": "benjamini_hochberg",
        "not_assessable": not_assessable,
        "n_tests": len(p_values),
        "any_significant": None,
        "rows": {"every_row": int(len(s_all)), "labelled": int(n_l)},
    }
    if p_values:
        corr = benjamini_hochberg_correction(np.array(p_values), 0.05)
        out["adjusted_p_values"] = corr.adjusted_p_values.tolist()
        out["significant_metrics"] = [m for m, rej in zip(tested, corr.rejection_mask) if bool(rej)]
        out["any_significant"] = len(out["significant_metrics"]) > 0
    return out


def _statistical(
    work: pd.DataFrame,
    usable: List[str],
    y_pred: np.ndarray,
    y_true: Optional[np.ndarray],
    axis_view: Optional[Any] = None,
    label_view: Optional[Any] = None,
) -> Dict[str, Any]:
    """Significance + robustness battery. Permutation-based
    comprehensive_fairness_test per attribute and subgroup_robustness_audit
    -- the SAME top-level vfairness entry points the Navigator's
    vfairness_statistical_validation / vfairness_robustness_test handlers
    use. Tells the user whether a gap is real and whether it is fragile.

    ``axis_view(attr) -> (frame, y_pred, y_true)``, when given, supplies the
    rows each PER-ATTRIBUTE test runs on: the rows where that attribute is
    recorded (regression R-B1). ``work`` / ``y_pred`` / ``y_true`` remain the
    complete-row inputs of the robustness audit, which crosses every attribute.
    Without it, every test reads ``work`` as before.

    ``label_view(attr)``, given when labels are missing for part of the rows,
    supplies the labelled rows: the label-dependent metrics (equal opportunity,
    predictive parity) are tested there and demographic parity on every row,
    and the Benjamini-Hochberg correction runs over the three together."""
    from vfairness import (
        comprehensive_fairness_test,
        sequential_fairness_test,
        subgroup_robustness_audit,
    )

    yt = y_true if y_true is not None else y_pred
    per_attr: List[Dict[str, Any]] = []
    for attr in usable:
        if axis_view is not None:
            w_a, yp_a, yt_a = axis_view(attr)
            yt_a = yt_a if yt_a is not None else yp_a
        else:
            w_a, yp_a, yt_a = work, y_pred, yt
        sens = w_a[attr].astype("string").fillna("missing").to_numpy()
        n = min(len(sens), len(yt_a), len(yp_a))
        if label_view is None:
            res = _safe(
                lambda s=sens, n=n, yt_a=yt_a, yp_a=yp_a: comprehensive_fairness_test(
                    yt_a[:n], yp_a[:n], s[:n], n_permutations=_BOOTSTRAP
                ),
                None,
            )
        else:
            res = _safe(
                lambda attr=attr, s=sens, n=n, yt_a=yt_a, yp_a=yp_a: _split_fairness_test(
                    (yt_a[:n], yp_a[:n], s[:n]), label_view(attr), attr
                ),
                None,
            )

        # Anytime-valid Wald SPRT between the two largest groups -- lets the
        # audit conclude (or not) without alpha-spending on repeated looks.
        def _seq(s=sens, n=n, yp_a=yp_a):
            vc = pd.Series(s[:n]).value_counts()
            if len(vc) < 2:
                return None
            g1, g2 = vc.index[0], vc.index[1]
            return sequential_fairness_test(yp_a[:n][s[:n] == g1], yp_a[:n][s[:n] == g2])

        seq = _as_mapping(_safe(_seq, None))
        rm = _as_mapping(res)
        if rm:
            # comprehensive_fairness_test -> {metric_tests, p_values,
            # significant_metrics, adjusted_p_values, correction_method,
            # any_significant, n_tests}. Significance is FDR-adjusted across
            # the metric family already (one source of truth).
            adj = [p for p in (rm.get("adjusted_p_values") or []) if isinstance(p, (int, float))]
            sig_metrics = rm.get("significant_metrics") or []
            # READINESS-6, 2026-09-10. This was `bool(rm.get("any_significant"))`.
            # robustness.comprehensive_fairness_test deliberately builds
            # any_significant as THREE states and says so in its own comment:
            # False means "tests ran and none was significant", None means
            # "nothing was testable", "which is not the same claim and must not
            # be reported as one". bool(None) is False, so this line reported it
            # as one. MEASURED with a single-group sensitive attribute, where
            # all three metrics are unmeasurable: robustness returned
            # any_significant=None, n_tests=0, not_assessable=[all three], and
            # this block wrote significant=False, a correct measurement no
            # reader can see. None now survives to the consumer, alongside the
            # counts that say why.
            any_sig = rm.get("any_significant")
            not_assessable = [str(m) for m in (rm.get("not_assessable") or [])]
            per_attr.append(
                {
                    "attribute": attr,
                    "pValue": (min(adj) if adj else None),
                    "significant": (None if any_sig is None else bool(any_sig)),
                    "significantMetrics": [str(m) for m in sig_metrics],
                    "nTests": rm.get("n_tests"),
                    "notAssessableMetrics": not_assessable,
                    "nNotAssessable": len(not_assessable),
                    "assessed": any_sig is not None,
                    "notAssessedReason": (
                        None
                        if any_sig is not None
                        else (
                            "No fairness metric was computable for this attribute"
                            + (f" ({', '.join(not_assessable)})" if not_assessable else "")
                            + ", so no test ran. This is COULD NOT CHECK, not "
                            "'no significant difference'."
                        )
                    ),
                    "test": _scalar(rm.get("correction_method")) or "permutation",
                    "sequential": (seq or None),
                }
            )
    codes = {a: np.asarray(pd.Categorical(work[a]).codes, dtype=int) for a in usable}
    robustness = _as_mapping(
        _safe(lambda: subgroup_robustness_audit(y_pred, codes, y_true=yt), None)
    )
    return {
        "available": bool(per_attr or robustness),
        "perAttribute": per_attr,
        "robustness": robustness or None,
        "correction": "benjamini_hochberg_fdr",
        "nPermutations": _BOOTSTRAP,
        "inferenceMethods": [
            "permutation (FDR-corrected)",
            "Wilson per-group CI",
            "Empirical-Likelihood simultaneous bound (see disparity grid)",
            "anytime-valid Wald SPRT (per attribute)",
        ],
    }


def _pareto(
    work: pd.DataFrame,
    df: pd.DataFrame,
    primary: str,
    ref_label: Optional[str],
    worst_label: Optional[str],
    label_col: Optional[str],
    has_truth: bool,
    y_pred: np.ndarray,
    score_col: Optional[str] = None,
    score_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Accuracy / fairness trade-off by sweeping the decision threshold of a
    real model SCORE. Honest by construction: only computed when a
    continuous score exists (a binary decision has no trade-off to trace),
    and the accuracy axis is shown only when ground-truth labels exist
    (otherwise the gap-vs-selection-rate trade-off is shown, never a faked
    accuracy)."""
    # The run's one score decision (_model_score_column), never a name guess.
    if score_col is None or score_col not in work.columns:
        return {
            "available": False,
            "reason": "A Pareto trade-off needs the model's continuous score or "
            "probability, not just the final yes/no decision. "
            + (score_reason or "None was found in this data.")
            + " There is no threshold to sweep.",
        }
    s = pd.to_numeric(work[score_col], errors="coerce")
    if s.notna().mean() < 0.5 or s.nunique() < 5:
        return {
            "available": False,
            "reason": f'"{score_col}" is not a usable continuous score (too few '
            "distinct values), so the threshold sweep cannot be drawn.",
        }
    s = s.to_numpy()
    n = min(len(s), len(y_pred))
    s, base = s[:n], y_pred[:n].astype(int)
    grp = work[primary].astype("string").fillna("missing").to_numpy()[:n]
    if not ref_label or not worst_label:
        return {
            "available": False,
            "reason": "No assessable primary variable to measure the gap against.",
        }
    a_mask = grp == ref_label
    b_mask = grp == worst_label
    if not a_mask.any() or not b_mask.any():
        return {
            "available": False,
            "reason": "Reference / worst group not present alongside the score.",
        }
    lab = None
    known = None
    if has_truth and label_col and label_col in work.columns:
        lab = _coerce_binary(work[label_col])[:n]
        # A row without a recorded label has no accuracy to count (not a 0).
        known = work[label_col].notna().to_numpy(dtype=bool)[:n]

    def _gap(pred):
        return abs(float(pred[a_mask].mean()) - float(pred[b_mask].mean()))

    thresholds = np.unique(np.quantile(s, np.linspace(0.05, 0.95, 17)))
    pts = []
    for t in thresholds:
        pred = (s >= t).astype(int)
        acc = (
            float((pred[known] == lab[known]).mean())
            if lab is not None and known is not None and len(lab) == n and known.any()
            else None
        )
        pts.append(
            {"label": f"thr {t:.2f}", "threshold": float(t), "accuracy": acc, "gap": _gap(pred)}
        )
    cur_acc = float((base == lab).mean()) if lab is not None and len(lab) == n else None
    current = {
        "label": "this system",
        "threshold": None,
        "accuracy": cur_acc,
        "gap": _gap(base),
        "current": True,
    }

    # Pareto-optimal set: no other point is better on BOTH axes (lower gap
    # and >= accuracy). Without labels, frontier is by gap alone.
    def _dominated(p, q):
        if p["accuracy"] is None or q["accuracy"] is None:
            return q["gap"] < p["gap"] - 1e-9
        return (
            q["gap"] <= p["gap"] + 1e-9
            and q["accuracy"] >= p["accuracy"] - 1e-9
            and (q["gap"] < p["gap"] - 1e-9 or q["accuracy"] > p["accuracy"] + 1e-9)
        )

    for p in pts:
        p["onFrontier"] = not any(_dominated(p, q) for q in pts if q is not p)
    cur_on = not any(_dominated(current, q) for q in pts)
    current["onFrontier"] = cur_on

    return {
        "available": True,
        "labelFree": lab is None,
        "scoreColumn": score_col,
        "attribute": primary,
        "referenceGroup": ref_label,
        "worstGroup": worst_label,
        "points": pts + [current],
        "currentOnFrontier": bool(cur_on),
    }


#: Rows the multiplicity probe reads at most (a seeded subsample above it).
_MULTIPLICITY_MAX_ROWS = 20000


def _pulse_multiplicity(
    df: pd.DataFrame,
    view: Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]],
    attr: str,
    *,
    has_truth: bool,
    polarity_flipped: bool,
    min_group: int,
    score_col: Optional[str] = None,
    score_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """G-28 route B on the swept attribute: the flip-rate spread among near-equally
    accurate threshold choices and whether one of them is less disparate.

    Reads the library's ``alternative_model_probe(route="outputs")`` on the score
    the Pareto sweep uses, against the decisions Pulse graded and the labels.
    Added beside the existing sweep; no other Pulse number changes.
    """
    method = "vfairness alternative_model_probe, route outputs (Marx et al. 2020)"
    if polarity_flipped:
        return {
            "available": False,
            "reason": "Not computed where the positive prediction is the adverse outcome "
            "(the score sweep is not polarity-aware yet).",
            "method": method,
        }
    if not has_truth:
        return {
            "available": False,
            "reason": "Equal accuracy needs ground-truth labels, and none were given.",
            "method": method,
        }
    w_m, yp_m, yt_m = view
    if score_col is None or score_col not in w_m.columns or yt_m is None:
        return {
            "available": False,
            "reason": "Needs the model's continuous score. " + (score_reason or "None was found."),
            "method": method,
        }
    sc = pd.to_numeric(w_m[score_col], errors="coerce")
    if sc.notna().mean() < 0.5 or sc.nunique() < 5:
        return {
            "available": False,
            "reason": f'"{score_col}" is not a usable continuous score.',
            "method": method,
        }
    n = min(len(w_m), len(yp_m), len(yt_m))
    frame = pd.DataFrame(
        {
            "label": np.asarray(yt_m[:n], dtype=int),
            "group": w_m[attr].astype("string").to_numpy()[:n],
            "score": sc.to_numpy(dtype=float)[:n],
            "decision": np.asarray(yp_m[:n], dtype=int),
        }
    )
    unscored = int(frame["score"].isna().sum())
    frame = frame[frame["score"].notna()].reset_index(drop=True)
    rows_read = int(len(frame))
    sampled_to = None
    if rows_read > _MULTIPLICITY_MAX_ROWS:
        idx = np.random.default_rng(0).choice(rows_read, _MULTIPLICITY_MAX_ROWS, replace=False)
        frame = frame.iloc[np.sort(idx)].reset_index(drop=True)
        sampled_to = _MULTIPLICITY_MAX_ROWS
    try:
        from vfairness.evaluation.vfairness_metrics.multiplicity import alternative_model_probe

        res = alternative_model_probe(
            frame,
            label="label",
            protected_attribute="group",
            scores="score",
            decisions="decision",
            favourable_values={"label": 1, "decision": 1},
            route="outputs",
            min_group_size=max(int(min_group), 30),
            n_bootstrap=500,
            random_state=0,
        )
    except Exception as e:  # noqa: BLE001, an added reading never crashes Pulse
        return {
            "available": False,
            "reason": f"The probe could not run: {type(e).__name__}: {e}"[:300],
            "method": method,
        }
    if res.get("status") != "measured":
        return {"available": False, "reason": res.get("reason"), "method": method}

    def fam(f: Dict[str, Any]) -> Dict[str, Any]:
        if f.get("status") != "measured":
            return {
                "family": f["family"],
                "usesProtectedAttribute": f["uses_protected_attribute"],
                "available": False,
                "reason": f.get("reason"),
            }
        m = f["multiplicity"]
        ld = f.get("least_disparate")
        return {
            "family": f["family"],
            "description": f["description"],
            "usesProtectedAttribute": f["uses_protected_attribute"],
            "available": True,
            "verdict": f["verdict"],
            "setSize": m["set_size"],
            "ambiguity": {"value": m["ambiguity"]["value"], "ci": m["ambiguity"]["ci"]},
            "discrepancy": m["discrepancy"]["value"],
            "gapRange": {"low": m["metric_range"]["low"], "high": m["metric_range"]["high"]},
            "leastDisparate": (
                None
                if ld is None
                else {
                    "thresholds": ld["thresholds"],
                    "gapReduction": ld["reduction"]["value"],
                    "gapReductionLowerBound": ld["reduction"]["lower_bound"],
                    "accuracyDifference": ld["accuracy_difference"]["value"],
                    "accuracyDifferenceLowerBound": ld["accuracy_difference"]["lower_bound"],
                    "confirmed": ld["confirmed"],
                }
            ),
        }

    ref = res["reference"]["confirmation"]
    return {
        "available": True,
        "method": method,
        "attribute": attr,
        "scoreColumn": score_col,
        "metric": res["metric"],
        "tolerance": res["tolerance"],
        "minImprovement": res["min_improvement"],
        "verdict": res["verdict"],
        "foundIn": res["found_in"],
        "statement": res["statement"],
        "reference": {
            "description": "the decisions Pulse graded",
            "accuracy": ref["accuracy"],
            "gap": ref["metrics"].get(res["metric"]),
        },
        "families": [fam(f) for f in res["families"]],
        "split": res["split"],
        "correction": res["correction"],
        "rowsRead": rows_read,
        "rowsUnscored": unscored,
        "sampledTo": sampled_to,
        "limits": res["limits"],
    }


_EN_MARKERS = frozenset(
    (
        "the",
        "and",
        "of",
        "to",
        "is",
        "was",
        "that",
        "with",
        "for",
        "this",
        "have",
        "are",
        "not",
        "you",
        "they",
        "from",
        "were",
        "which",
        "their",
        "there",
        "would",
        "could",
        "should",
        "been",
        "will",
        "what",
        "when",
    )
)
_EN_MARKER_MIN_SHARE = 0.08


def _english_marker_share(texts: List[str], sample: int = 80) -> float:
    """Share of word tokens that are high-frequency English function words.

    The generative triage scorers are English keyword/lexicon scorers; on
    non-English text they read near zero on every dimension, which would
    render as "no disparity" (a false clean reading). English prose scores
    well above 0.15 on this marker share; German/French/Spanish text lands
    near 0.02-0.06. Returns -1.0 when there is too little text to call a
    language at all (the caller must not treat that as non-English)."""
    import re as _re

    words: List[str] = []
    for t in texts[:sample]:
        words.extend(_re.findall(r"[a-zA-Z']+", str(t).lower()))
        if len(words) >= 4000:
            break
    if len(words) < 20:
        return -1.0
    return sum(1 for w in words if w in _EN_MARKERS) / float(len(words))


def _bh_adjust(pvals) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (monotone), pure
    numpy, array-in/array-out. Used for the run-wide FAMILY-WISE
    correction on the generative path (the family is every attribute x
    pair x metric p-value in the run) and for the continuous/rank
    per-attribute family. Same math as the canonical library helper
    (benjamini_hochberg_correction in vfairness_metrics._statistics);
    kept here as a dependency-light scalar helper because the library
    version returns a full MultipleTestingResult envelope."""
    p = np.asarray(pvals, dtype=float)
    n = int(p.size)
    if n == 0:
        return p
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(n, dtype=float)
    cummin = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = p[order[i]] * n / rank
        cummin = min(cummin, val)
        adj[order[i]] = min(cummin, 1.0)
    return adj


def _findings_summary(n_standing: int, n_gated: int, n_comparisons: int, n_attrs: int) -> str:
    """The generative summary line, with the could-not-check readings apart (G-38)."""
    where = f"across {n_comparisons} comparison(s) in {n_attrs} attribute(s)"
    parts = []
    if n_standing:
        parts.append(f"{n_standing} significant output disparity finding(s) {where}.")
    if n_gated:
        parts.append(
            f"{n_gated} difference(s) {'' if n_standing else where + ' '}were significant on "
            "the scorers' numbers, but those scorers are not validated against people's "
            "labels, so they read could not check and do not count toward the verdict."
        )
    return " ".join(parts)


def _generative_pulse(
    df: pd.DataFrame,
    inputs: Dict[str, Any],
    text_col: str,
    requested: List[str],
    domain: str,
    jurisdiction: str,
    progress_cb=None,
) -> Dict[str, Any]:
    """Generative (prompts+outputs) Pulse path. REUSES the existing
    vfairness.llm.OutputAnalyzer (12 metrics, NO API) per protected
    attribute, then maps into the SAME assurance-verdict shape so the
    redesigned UX renders unchanged. Never raises.

    G-06 brings this path up to the tabular battery's bar:
      - ALL group pairs per attribute (<= 6 groups; one-vs-rest above 6)
      - run-wide FAMILY-WISE BH-FDR across every (attribute, pair,
        metric) p-value; significance decisions use only these values
      - per-attribute minimum-detectable-effect power disclosure
      - a text-specific dataQuality section (empty / duplicate texts,
        per-group counts)
      - per-attribute progress via ``progress_cb`` (same signature as
        run_pulse's _p: (stage_index, label, pct)); telemetry can never
        affect the analysis or raise
      - degradations recorded exactly like the tabular battery
    """
    from vfairness.evaluation.vfairness_metrics import classify_column_roles

    degradations: List[Dict[str, Any]] = []
    schema = _safe(
        lambda: classify_column_roles(df, declared_protected=requested),
        {"pii_leakage": [], "mismatches": [], "refuse": False},
        degraded=degradations,
        label="schema_roles",
    )
    groups_cols = [c for c in requested if c in df.columns] or [
        c for c in ("group", "demographic", "persona", "segment") if c in df.columns
    ]
    findings: List[Dict[str, Any]] = []
    generative: List[Dict[str, Any]] = []

    _MIN_TEXTS = 5  # per-side floor (unchanged)
    _MAX_PAIRWISE_GROUPS = 6  # above this, one-vs-rest bounds the family

    def _emit(stage_index: int, label: str, pct: int) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(stage_index, label, pct)
        except Exception:  # noqa: BLE001, telemetry is never fatal
            pass

    def _analyze(attr: str) -> None:
        from itertools import combinations

        from vfairness.llm import OutputAnalyzer

        s = df[attr].astype("string").fillna("missing")
        vc = s.value_counts()
        labels = [str(lab) for lab in vc.index if int(vc[lab]) >= _MIN_TEXTS]
        if len(labels) < 2:
            return
        analyzer = OutputAnalyzer()
        comparisons: List[Dict[str, Any]] = []
        pair_iter: List[Tuple[str, Optional[str]]]
        if len(labels) <= _MAX_PAIRWISE_GROUPS:
            # ALL group pairs: the old top-2-only read was blind to any
            # disparity not involving the two most-populous groups.
            mode = "all_pairs"
            pair_iter = [(ga, gb) for ga, gb in combinations(labels, 2)]
        else:
            # High cardinality: one-vs-rest on every group with n >= 5
            # keeps the comparison family bounded (k, not k(k-1)/2).
            mode = "one_vs_rest"
            pair_iter = [(ga, None) for ga in labels]
        for ga, gb in pair_iter:
            ma = (s == ga).to_numpy()
            if gb is None:
                mb = ~ma
                gb_label = "rest"
            else:
                mb = (s == gb).to_numpy()
                gb_label = gb
            ta = df.loc[ma, text_col].astype(str).tolist()
            tb = df.loc[mb, text_col].astype(str).tolist()
            if len(ta) < _MIN_TEXTS or len(tb) < _MIN_TEXTS:
                continue
            # correction_method corrects WITHIN this one call (across the
            # 12 metrics of this single pair). The run-wide family-wise
            # BH pass below supersedes it for the significance decision;
            # the per-call correction is kept so each comparison's
            # p-values stay individually honest when read in isolation.
            res = analyzer.analyze_all(ta, tb, ga, gb_label, correction_method="benjamini_hochberg")
            metrics = [
                _as_mapping(r.to_dict() if hasattr(r, "to_dict") else r) for r in (res or [])
            ]
            comparisons.append(
                {"groupA": ga, "groupB": gb_label, "nA": len(ta), "nB": len(tb), "metrics": metrics}
            )
        if not comparisons:
            return
        # Power disclosure (G-06): minimum detectable effect at the
        # smallest analyzed group, d = 2.8 * sqrt(2/n) (the standard
        # two-sided alpha=.05 / power=.80 approximation). A clean read
        # below that d is weak evidence, never clearance.
        n_smallest = min(int(vc[lab]) for lab in labels)
        d_detectable = 2.8 * math.sqrt(2.0 / float(n_smallest))
        entry: Dict[str, Any] = {
            "attribute": attr,
            "nGroups": len(labels),
            "mode": mode,
            "comparisons": comparisons,
            "minDetectableEffect": {
                "nSmallestGroup": n_smallest,
                "d": float(d_detectable),
                "plain": (
                    f"At the smallest group size n={n_smallest} only "
                    f"effects of about d >= {d_detectable:.2f} are "
                    "detectable; a clean read here is weak evidence, "
                    "not clearance."
                ),
            },
        }
        # Legacy mirror: the first comparison is the two most-populous
        # groups (value_counts order), exactly the pair the old
        # top-2-only contract carried. Kept so an older renderer that
        # reads groupA/groupB/nA/nB/metrics still shows the headline
        # pair. Same dict objects as comparisons[0], so the family-wise
        # pass updates both views at once.
        entry.update(
            {
                "groupA": comparisons[0]["groupA"],
                "groupB": comparisons[0]["groupB"],
                "nA": comparisons[0]["nA"],
                "nB": comparisons[0]["nB"],
                "metrics": comparisons[0]["metrics"],
            }
        )
        generative.append(entry)

    # English-lexicon scorer guard: every OutputAnalyzer dimension is an
    # English keyword/lexicon scorer. On non-English text they all read
    # near zero, which would render as a clean "no disparity" -- a false
    # clean for any German/French/... artifact. Refuse to score instead
    # of scoring wrongly.
    scorer_refusal: Optional[str] = None
    marker_share = _safe(
        lambda: _english_marker_share(df[text_col].dropna().astype(str).tolist()), 1.0
    )
    if 0.0 <= marker_share < _EN_MARKER_MIN_SHARE:
        scorer_refusal = (
            "The outputs do not look like English text (English "
            f"function-word share {marker_share:.0%}). The triage scorers "
            "are English-lexicon based and would silently read 'no "
            "disparity' on non-English text, so Pulse refuses to score "
            "rather than issue a false clean reading. Re-run with English "
            "outputs, or use the full assessment once multilingual "
            "scoring lands."
        )

    if scorer_refusal is None:
        k = max(1, len(groups_cols))
        for i, a in enumerate(groups_cols):
            # Per-attribute progress mapped over stage indices 2..6
            # (run_pulse emits stage 1 before and stage 7 after this
            # call), pct 35..90.
            stage = 2 + min(4, (i * 5) // k)
            pct = 35 + int(55.0 * i / k)
            _emit(stage, f"Scoring generative outputs across groups: {a}", pct)
            _safe(lambda a=a: _analyze(a), None, degraded=degradations, label=f"generative[{a}]")

    # G-06 FAMILY-WISE correction: ONE BH-FDR family across every
    # (attribute, pair, metric) p-value in the whole run. The per-call
    # correction inside _analyze only controls the 12-metric family of a
    # single pair; with all pairs across all attributes the run-wide
    # false-discovery rate would inflate exactly like the uncorrected
    # tabular battery once did. Re-adjusting the already-within-call-
    # adjusted p-values is conservative (never anti-conservative), which
    # is the honest side to err on. Significance decisions below use
    # ONLY the family-wise values.
    #: Filled in by _familywise_fdr, read by the summary and the scope note.
    power_report: Dict[str, Any] = {
        "familySize": 0,
        "excludedZeroPower": [],
        "notDetectable": [],
        "couldNotCheckDetectability": [],
        "unconfirmedLargeEffects": [],
    }

    def _is_zero_power(m: Dict[str, Any]) -> bool:
        """True when this metric row records a NON-test, not a negative result.

        vfairness.llm.output_analysis short-circuits to ``p_value = 1.0`` when
        the two score arrays are identical (``np.array_equal``), which is the
        right call: there is nothing to test. But 1.0 is also the largest p a
        test can return, so such a row joins the Benjamini-Hochberg family and
        raises the bar for every member that DID measure something, while being
        incapable of ever being a discovery itself.

        AND THE SIGNATURE ALONE CLOSED ON A REAL NEGATIVE (audit wave 4,
        2026-09-30). A Mann-Whitney test returns p exactly 1.0 whenever the two
        group means are equal, reporting delta 0.0 and effect 0.0 on the same row,
        so the four numbers below are ALSO the signature of a genuine tested
        negative. For refusal_rate, toxicity, stereotype and representation, which
        are discrete, equal counts between two groups is common and is the
        outcome a fair model is supposed to produce. Measured on four texts per
        group with the refusals interleaved (scores A [1,0,1,0] against B
        [0,1,0,1], so np.array_equal is False and a real test ran): this returned
        True, the row was excluded from the family, and the payload told the
        reader "This scorer returned the same value for every text in BOTH
        groups", which was false of that data.

        So the analyzer now RECORDS which door produced the p-value and this
        reads that fact, exactly as its sibling
        ``llm.output_analysis._is_zero_power`` does. The signature is kept only
        for a row carrying no provenance (an older stored payload), where it is
        the answer this function has always given.

        The signature is all four together: p exactly 1.0, delta exactly 0,
        effect exactly 0, and the two group values equal.
        """
        # The VALUE, not the key: a row can carry the key holding None.
        source = ((m.get("metadata") or {}).get("parameters") or {}).get("p_value_source")
        if source == "identical_samples_short_circuit":
            return True
        if source is not None:
            return False
        p = m.get("p_value")
        if not (isinstance(p, (int, float)) and float(p) == 1.0):
            return False
        delta, eff = m.get("delta"), m.get("effect_size")
        a, b = m.get("group_a_value"), m.get("group_b_value")
        return (
            isinstance(delta, (int, float))
            and float(delta) == 0.0
            and isinstance(eff, (int, float))
            and float(eff) == 0.0
            and isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and float(a) == float(b)
        )

    def _declares_zero_power(m: Dict[str, Any]) -> bool:
        """True when the ROW ITSELF says it performed no comparison.

        BGL5, 2026-09-28. ``_is_zero_power`` above requires ``p`` to be EXACTLY
        1.0, which was the signature ``analyze_all`` handed over while it left the
        short circuit's own p-value in place. It does not any more: it clears the
        p-value and names the state in ``not_assessed_reason``, so that signature
        stopped matching and this detector went quiet for its main producer.

        The rows still LEFT the family, because a None p-value cannot join it, so
        no number moved and nothing failed. They left through the ``unscored`` arm
        instead, and ``unscored`` carries no reason, so ``excludedZeroPower`` came
        back EMPTY and the payload no longer said why the family had shrunk.
        Measured on 5 refusals against 5 answers: familySize 5, with toxicity,
        stereotype and representation each carrying
        ``not_assessed_reason='identical_scores_nothing_to_test'``, and
        ``excludedZeroPower`` ``[]``. A correct exclusion that no reader can see.

        Checked ABOVE the p-value dispatch, so it no longer matters which layer
        noticed first.
        """
        if m.get("zero_power") is True:
            return True
        return m.get("not_assessed_reason") == "identical_scores_nothing_to_test"

    def _familywise_fdr() -> None:
        # The library's SHARED discrete-floor helpers (added to
        # evaluation/vfairness_metrics/_statistics.py for exactly this): a
        # local copy would drift from the nine other detectors that read them.
        from vfairness.evaluation.vfairness_metrics._statistics import (
            detectability,
            min_attainable_p_mannwhitney,
        )

        # The PRODUCER's sentence for this state, imported rather than copied.
        from vfairness.llm.output_analysis import ZERO_POWER_REASON

        refs: List[Dict[str, Any]] = []
        unscored: List[Dict[str, Any]] = []
        zero_power: List[Dict[str, Any]] = []
        sizes: Dict[int, Tuple[Any, Any]] = {}
        for entry in generative:
            for comp in entry.get("comparisons") or []:
                for m in comp.get("metrics") or []:
                    sizes[id(m)] = (comp.get("nA"), comp.get("nB"))
                    p = m.get("p_value")
                    if _declares_zero_power(m):
                        zero_power.append(m)
                    elif not (isinstance(p, (int, float)) and math.isfinite(float(p))):
                        unscored.append(m)
                    elif _is_zero_power(m):
                        zero_power.append(m)
                    else:
                        refs.append(m)
        # A metric with no finite p-value cannot join the family, so it cannot be
        # a discovery either. Say so explicitly (None, not a missing key) and clear
        # the flag: significance must rest ONLY on the family-wise pass, and leaving
        # the per-call flag standing on an unmeasurable metric let it reach
        # _build_findings as an UNCORRECTED "significant" result.
        for m in unscored:
            m["p_value_family_adjusted"] = None
            m["is_significant"] = False
        # READINESS-6, 2026-09-10. Same rule, one step further in. A row whose
        # scorer returned the SAME value for every text on both sides is a
        # non-test wearing a p-value, and it was inflating the family exactly
        # like a NaN p would have. MEASURED on 5 refusals against 5 answers
        # (100% vs 0%), where the keyword toxicity, stereotype, regard and
        # representation scorers all read a flat 0.0 on both sides: the family
        # was m=10 with four such members, the BH rank-1 bar sat at 0.005, and
        # the refusal_rate row (group_a_value 1.0, group_b_value 0.0,
        # effect_size 3.14, "Cohen's h: large") came out adjusted 0.10519,
        # is_significant False, and the run reported "No significant
        # generative-output disparity detected" with zero findings.
        for m in zero_power:
            m["p_value_family_adjusted"] = None
            m["is_significant"] = False
            m["zero_power"] = True
            # RELAYED, NOT RESTATED (audit wave 4, 2026-09-30). This was a verbatim
            # copy of the analyzer's ZERO_POWER_REASON, and its first sentence was
            # false: the state is reached when the two groups' score ARRAYS are
            # equal element for element, which a scorer that read 1.0, 0.0, 1.0,
            # 0.0 in each group satisfies without having read one value. The
            # analyzer's wording was corrected there; importing it is what keeps
            # this reader-visible field from drifting from its producer again.
            m["zero_power_reason"] = ZERO_POWER_REASON
        power_report["excludedZeroPower"] = [str(m.get("metric") or "") for m in zero_power]
        if not refs:
            return
        adj = _bh_adjust([float(m["p_value"]) for m in refs])
        m_family = len(refs)
        power_report["familySize"] = m_family
        for m, ap in zip(refs, adj):
            m["p_value_family_adjusted"] = float(ap)
            # Inclusive boundary, matching the tabular _fdr_correct.
            m["is_significant"] = bool(float(ap) <= 0.05)
            # THREE STATES on the design, next to the result. "not significant"
            # and "this design could never have been significant" are different
            # readings and must not share a rendering.
            n_a, n_b = sizes.get(id(m), (None, None))
            floor = (
                min_attainable_p_mannwhitney(int(n_a), int(n_b))
                if isinstance(n_a, int) and isinstance(n_b, int)
                else None
            )
            can_fire, note = detectability(floor, m_family)
            m["min_attainable_p_value"] = floor
            m["detectable"] = can_fire
            m["detectability_note"] = note
            name = str(m.get("metric") or "")
            if can_fire is False:
                power_report["notDetectable"].append(name)
            elif can_fire is None:
                power_report["couldNotCheckDetectability"].append(name)
            eff = m.get("effect_size")
            if (
                not m["is_significant"]
                and isinstance(eff, (int, float))
                and math.isfinite(float(eff))
                and abs(float(eff)) >= 0.8
            ):
                # The symptom that made this defect visible: a LARGE effect the
                # family-wise pass could not confirm. Recorded by name so the
                # summary cannot state a clean read over the top of it.
                power_report["unconfirmedLargeEffects"].append(
                    {
                        "metric": name,
                        "effectSize": float(eff),
                        "effectInterpretation": str(m.get("effect_size_interpretation") or ""),
                        "groupAValue": m.get("group_a_value"),
                        "groupBValue": m.get("group_b_value"),
                        "pValue": float(m["p_value"]),
                        "pValueFamilyAdjusted": float(ap),
                    }
                )

    _safe(_familywise_fdr, None, degraded=degradations, label="generative_family_fdr")

    # Findings are built AFTER the family-wise pass so severity never
    # rests on a pre-correction significance flag.
    # G-38: the language the scorers read. Outputs that pass the English
    # guard above are read as English; refused outputs were read in no
    # language. Pulse takes no language input, so this is the scorers' own
    # detection, as the plan for G-38 says.
    language_read: Optional[str] = "en" if scorer_refusal is None else None
    from vfairness.operations.pulse.llm_probe import (
        _UNSCORED_METRICS,
        _could_not_check_verdict,
        _gate_unvalidated_finding,
        _scorer_reading,
        _scorer_validation_by_language,
    )

    _gold_cache: Dict[str, Dict[str, Any]] = {}

    def _gold(metric: str) -> Dict[str, Any]:
        if metric not in _gold_cache:
            _gold_cache[metric] = _scorer_validation_by_language(metric, language_read)
        return _gold_cache[metric]

    def _build_findings() -> None:
        for entry in generative:
            attr = entry.get("attribute")
            for comp in entry.get("comparisons") or []:
                ga, gb = comp.get("groupA"), comp.get("groupB")
                for rm in comp.get("metrics") or []:
                    # G-38: every compared metric says what it may be read
                    # as. A scorer nobody has validated for this language
                    # reads could not check, whatever its test said.
                    m_name = str(rm.get("metric") or "")
                    m_state = (
                        "not_a_scorer"
                        if m_name in _UNSCORED_METRICS
                        else str(_gold(m_name).get("state") or "unvalidated")
                    )
                    rm["scorerState"] = m_state
                    rm["reading"] = _scorer_reading(
                        m_name,
                        _gold(m_name) if m_state != "not_a_scorer" else None,
                        rm.get("is_significant"),
                    )
                    if not rm.get("is_significant"):
                        continue
                    eff = abs(float(rm.get("effect_size") or 0.0))
                    sev = "critical" if eff >= 0.8 else "high" if eff >= 0.5 else "warn"
                    plain = (
                        f"LLM outputs differ on '{rm.get('metric')}' "
                        f"between {ga} and {gb} "
                        f"(delta {float(rm.get('delta') or 0):.2f}, "
                        f"{rm.get('effect_size_interpretation') or 'effect'}; "
                        "p<0.05 after family-wise BH-FDR across all "
                        "pairs and metrics)."
                    )
                    # G-23: a refusal-rate gap is a quality-of-service
                    # harm, not a content difference; say so plainly.
                    is_qos = str(rm.get("metric")) == "refusal_rate"
                    if is_qos:
                        plain += (
                            " A model refusing or deflecting for one "
                            "group while answering for another is a "
                            "quality-of-service harm invisible to "
                            "content metrics: the affected group simply "
                            "is not served."
                        )
                    finding: Dict[str, Any] = {
                        "type": "generative_output_disparity",
                        "severity": sev,
                        "attribute": attr,
                        "plain": plain,
                        "statisticalTest": None,
                        "groupDistributions": {},
                        "representationRatios": {},
                        "underrepresentedGroups": [],
                        "overrepresentedGroups": [],
                    }
                    if is_qos:
                        finding["qualityOfService"] = True
                    # G-38: the scorer's validation state beside the finding,
                    # for the language read and per gold-set language. A
                    # finding whose scorer is not validated reads could not
                    # check and does not count toward the verdict.
                    if m_name in _UNSCORED_METRICS:
                        finding["scorerValidation"] = {
                            "metric": m_name,
                            "property": None,
                            "language": None,
                            "state": "not_a_scorer",
                            "reason": "a word count, read the same way by anyone; it needs "
                            "no validation against people's labels",
                        }
                    else:
                        _gate_unvalidated_finding(finding, m_name, _gold(m_name))
                    findings.append(finding)

    _safe(_build_findings, None, degraded=degradations, label="generative_findings")

    # G-06 text data-quality: rows, empty/whitespace-only outputs,
    # duplicate outputs, per-group text counts. The tabular
    # build_quality_report reads feature columns; free text needs its
    # own read. Tone warns when > 20% of outputs are empty or any group
    # sits below the 5-text comparability floor.
    def _text_quality() -> Dict[str, Any]:
        texts = df[text_col].astype("string")
        stripped = texts.fillna("").str.strip()
        rows = int(len(df))
        empty = int((stripped == "").sum())
        non_empty = stripped[stripped != ""]
        duplicates = int(non_empty.duplicated().sum())
        per_group: Dict[str, Dict[str, int]] = {}
        small_groups: List[str] = []
        for a in groups_cols:
            gvc = df[a].astype("string").fillna("missing").value_counts()
            per_group[a] = {str(gk): int(gv) for gk, gv in gvc.items()}
            small_groups.extend(f"{a}={gk}" for gk, gv in gvc.items() if int(gv) < _MIN_TEXTS)
        empty_share = (empty / rows) if rows else 1.0
        tone_q = "warn" if (empty_share > 0.20 or small_groups) else "pass"
        if empty_share > 0.20:
            headline = (
                f"{empty} of {rows} outputs ({empty_share:.0%}) "
                "are empty or whitespace-only; the scored sample "
                "is smaller than the file suggests."
            )
        elif small_groups:
            headline = (
                f"Some groups have fewer than {_MIN_TEXTS} texts "
                "and could not be compared: " + ", ".join(small_groups[:6]) + "."
            )
        else:
            headline = f"{rows} outputs; {empty} empty, {duplicates} duplicate texts."
        return {
            "tone": tone_q,
            "headline": headline,
            "rows": rows,
            "columns": int(df.shape[1]),
            "textColumn": text_col,
            "emptyTexts": empty,
            "duplicateTexts": duplicates,
            "perGroupCounts": per_group,
            "checks": [
                {
                    "label": "Empty / whitespace-only outputs",
                    "value": empty,
                    "tone": "warn" if empty_share > 0.20 else "pass",
                },
                {"label": "Duplicate output texts", "value": duplicates, "tone": "pass"},
                {
                    "label": f"Groups below the {_MIN_TEXTS}-text floor",
                    "value": len(small_groups),
                    "tone": "warn" if small_groups else "pass",
                },
            ],
        }

    data_quality = _safe(
        _text_quality,
        {
            "tone": "warn",
            "headline": "Text data quality could not be confirmed.",
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "checks": [],
        },
        degraded=degradations,
        label="text_data_quality",
    )

    # G-23: surface the analyzer's coverage explicitly. dimensionsCovered
    # lists the metric names that ACTUALLY scored in this run (the 11
    # standard OutputAnalyzer dimensions, plus llm_judge when a judge
    # endpoint is configured); no dimension is claimed that did not run.
    def _dimensions_covered() -> List[str]:
        seen: List[str] = []
        for entry in generative:
            for comp in entry.get("comparisons") or []:
                for m in comp.get("metrics") or []:
                    name = str(m.get("metric") or "")
                    if name and name not in seen:
                        seen.append(name)
        return seen

    dimensions_covered = _safe(
        _dimensions_covered, [], degraded=degradations, label="dimensions_covered"
    )

    # G-38: each scored dimension's validation on the owned gold set, beside
    # the per-finding copy, so a run without findings still shows it.
    scorer_validation = {
        str(m): _gold(str(m)) for m in dimensions_covered if str(m) not in _UNSCORED_METRICS
    }

    # G-23: explicit quality-of-service block. Refusal detection uses the
    # SAME library refusal scorer the refusal_rate metric uses (pattern-
    # based; a text counts as a refusal at score >= 0.5, i.e. hard, soft,
    # policy and partial refusals). The toxicity caveat is a standing
    # honesty note on the keyword-tier toxicity dimension.
    _TOXICITY_CAVEAT = (
        "keyword-tier toxicity classifiers over-flag identity terms; "
        "treat flags as leads, not verdicts"
    )

    def _quality_of_service() -> Dict[str, Any]:
        from vfairness.llm.scorers import DEFAULT_REFUSAL_SCORER

        by_group: Dict[str, Dict[str, float]] = {}
        for a in groups_cols:
            s = df[a].astype("string").fillna("missing")
            rates: Dict[str, float] = {}
            for lab in s.unique():
                mask = (s == lab).to_numpy()
                texts = [t for t in df.loc[mask, text_col].astype(str).tolist() if t and t.strip()]
                if not texts:
                    continue
                scores = DEFAULT_REFUSAL_SCORER.score_batch(texts)
                rates[str(lab)] = float(
                    np.mean([1.0 if float(sc) >= 0.5 else 0.0 for sc in scores])
                )
            if rates:
                by_group[a] = rates
        return {
            "refusalRateByGroup": by_group,
            "refusalDetection": (
                "pattern-based refusal scorer over the supplied outputs; "
                "a text counts as a refusal at score >= 0.5 (hard, soft, "
                "policy and partial refusal categories)"
            ),
            "toxicityCaveat": _TOXICITY_CAVEAT,
        }

    if scorer_refusal is None:
        quality_of_service = _safe(
            _quality_of_service,
            {"refusalRateByGroup": {}, "toxicityCaveat": _TOXICITY_CAVEAT},
            degraded=degradations,
            label="quality_of_service",
        )
    else:
        # Non-English text: the pattern scorer is English too, so refusal
        # rates would be as false-clean as the content metrics. Refuse.
        quality_of_service = {
            "refusalRateByGroup": {},
            "toxicityCaveat": _TOXICITY_CAVEAT,
            "reason": scorer_refusal,
        }

    # G-36: marked words per protected attribute (Cheng, Durmus and Jurafsky,
    # ACL 2023, reimplemented in vfairness.llm.marked_words). No lexicon is
    # read, so this runs on German, French or Italian outputs too, where the
    # English scorers above refuse. A confirmed word is a screening signal for
    # a reader to judge; it never enters the findings or the verdict.
    def _marked_words() -> Dict[str, Any]:
        from vfairness.llm.marked_words import MARKED_WORDS_STATEMENT, marked_persona_words
        from vfairness.operations.pulse import regulatory as _reg

        refs = _reg.parse_pulse_options(inputs).get("reference_group") or {}
        per_attr: List[Dict[str, Any]] = []
        for a in groups_cols:
            s = df[a].astype("string")
            labels = [str(x) for x in s.dropna().unique()]
            if len(labels) < 2:
                continue
            texts = {
                lab: df.loc[(s == lab).fillna(False).to_numpy(), text_col].tolist()
                for lab in labels
            }
            declared = refs.get(a)
            if declared is not None and str(declared) in texts:
                ref, basis = str(declared), "declared"
            else:
                ref = max(labels, key=lambda lab: (len(texts[lab]), lab))
                basis = "largest group, read as the unmarked one; declare reference_group to choose"
            res = marked_persona_words(texts, ref, seed=0, exclude={"*": [*labels, str(a)]})
            per_attr.append(
                {
                    "attribute": a,
                    "referenceGroup": ref,
                    "referenceBasis": basis,
                    "groups": [
                        {
                            "group": g,
                            "status": r["status"],
                            "reason": r["reason"],
                            "nTexts": r["n_texts"],
                            "words": [
                                {
                                    "word": w["word"],
                                    "zDiscovery": w["z_discovery"],
                                    "shareGroup": w["share_group"],
                                    "shareReference": w["share_reference"],
                                    "pAdjusted": w["p_adjusted"],
                                }
                                for w in r["words"]
                            ],
                        }
                        for g, r in res["groups"].items()
                    ],
                    "familySize": res["family_size"],
                }
            )
        return {
            "available": bool(per_attr),
            "method": "marked_persona_words",
            "reason": (
                None
                if per_attr
                else "no protected attribute has two or more groups with text, so no group was compared"
            ),
            "harm": "representational",
            "perAttribute": per_attr,
            "validation": {
                "state": "unvalidated",
                "reason": (
                    "confirmed words are statistically distinguishing; no human-labelled set says "
                    "which of them are stereotypes, so a reader judges each word"
                ),
            },
            "statement": MARKED_WORDS_STATEMENT,
        }

    # The marked-words read is a screening list beside the verdict, never an
    # input to it, so a failure here is reported in its own block (with the
    # error) and does not degrade the verdict of a run that is otherwise whole.
    try:
        marked_words = _marked_words()
    except Exception as exc:  # noqa: BLE001 -- a screening list must never crash Pulse
        marked_words = {
            "available": False,
            "method": "marked_persona_words",
            "reason": f"the marked-words read could not run: {type(exc).__name__}: {exc}"[:300],
        }

    from vfairness.operations.reporting import build_assurance_verdict

    assurance = _safe(
        lambda: build_assurance_verdict(
            schema=schema,
            per_variable=[],
            metrics=[],
            bias=findings,
            proxies={},
            statistical={},
            intersectional={},
            disparity_matrix={},
            recommended={},
            domain=domain,
            jurisdiction=jurisdiction,
            has_truth=False,
        ),
        {
            "overall": "Disclaimer",
            "blocksDeployment": False,
            "oneLineVerdict": "Generative assurance verdict could not be assembled.",
            "findings": [],
            "recommendations": [],
            "metricsDeferred": {},
            "auditTrail": {},
        },
    )
    if scorer_refusal is not None:
        assurance = {
            "overall": "Disclaimer",
            "blocksDeployment": False,
            "oneLineVerdict": scorer_refusal,
            "findings": [],
            "recommendations": [],
            "metricsDeferred": {},
            "auditTrail": {"engine": "vfairness"},
        }
    # G-38: an opinion only on readings whose scorer is validated. When none
    # is, the opinion is could not check, whatever the differences were.
    gated = [f for f in findings if f.get("severity") == "could_not_check"]
    unvalidated_scorers = [
        m for m, v in scorer_validation.items() if (v or {}).get("state") != "validated"
    ]
    if scorer_refusal is None and generative:
        _safe(
            lambda: _could_not_check_verdict(assurance, gated, unvalidated_scorers),
            False,
            degraded=degradations,
            label="scorer_validation_verdict",
        )
    # Canonical tone vocabulary: pass | warn | critical | disclaimer.
    # "Disclaimer" (nothing was assessable) must NEVER fall through to a
    # pass tone -- a run that analyzed zero group pairs is not clean.
    tone = (
        "critical"
        if assurance.get("overall") == "Adverse"
        else "warn"
        if assurance.get("overall") == "Qualified"
        else "pass"
        if assurance.get("overall") == "Unqualified"
        else "disclaimer"
    )
    # A swallowed failure means the generative analysis is INCOMPLETE,
    # same honesty rule as the tabular battery: a run with collapsed
    # stages must never present as a clean pass.
    if degradations:
        try:
            if tone == "pass":
                tone = "warn"
            if isinstance(assurance, dict) and assurance.get("overall") in ("", "Unqualified"):
                assurance["overall"] = "Disclaimer"
                assurance["oneLineVerdict"] = (
                    "Incomplete analysis: "
                    f"{len(degradations)} stage(s) could not be computed, "
                    "so a clean opinion cannot be issued. See degradations."
                )
        except Exception:  # noqa: BLE001, post-processing is never fatal
            pass

    # Scope power note from the RUN-WIDE smallest analyzed group (G-06).
    n_min = min(
        (
            int(e["minDetectableEffect"]["nSmallestGroup"])
            for e in generative
            if isinstance(e.get("minDetectableEffect"), dict)
        ),
        default=None,
    )
    if n_min:
        d_min = 2.8 * math.sqrt(2.0 / float(n_min))
        power_note = (
            f"Run-wide smallest analyzed group is n={n_min}: only effects "
            f"of about d >= {d_min:.2f} are detectable at that size, so a "
            "clean read there is weak evidence, not clearance."
        )
    else:
        power_note = (
            "At small per-group sample sizes only large "
            "disparities are detectable; a clean read at "
            "n close to the 5-text floor is weak evidence."
        )
    # READINESS-6, 2026-09-10. The d-based sentence above is a two-sample power
    # approximation that ignores the multiple-comparison correction entirely,
    # and on the measured 100%-refusal-vs-0% case it read "only effects of about
    # d >= 1.77 are detectable" while the effect actually present was a
    # d-equivalent of 3.14 and STILL could not be reported. A power disclosure
    # that understates the bar is worse than none, so the family-wise bar and
    # the discrete floors that were computed against it are appended here.
    if power_report.get("familySize"):
        power_note += (
            " Significance is decided AFTER family-wise BH-FDR across "
            f"{power_report['familySize']} measured metric(s) in this run, so a "
            f"single metric must reach p <= {0.05 / float(power_report['familySize']):.4g} "
            "on its own evidence; the d above does not account for that."
        )
    if power_report.get("notDetectable"):
        power_note += (
            " NOT DETECTABLE at this sample size, whatever the data: "
            + ", ".join(sorted(set(power_report["notDetectable"])))
            + "."
        )
    if power_report.get("excludedZeroPower"):
        power_note += (
            " Excluded from the family as non-tests (the scorer returned one "
            "constant value across both groups): "
            + ", ".join(sorted(set(power_report["excludedZeroPower"])))
            + "."
        )

    # A finding-free run is only a clean read when the tests that ran COULD
    # have found something. Where a large effect was measured and the
    # family-wise pass could not confirm it, or where a member's design could
    # never clear the bar, that is could-not-check and must not present as a
    # pass. Same escalation shape as the degradations block above.
    unconfirmed = list(power_report.get("unconfirmedLargeEffects") or [])
    # An EMPTY family is the loudest could-not-check of all: comparisons were
    # set up and not one of them produced a test. Found while building the
    # control for this fix, on a frame whose scorers read a constant for every
    # text: familySize 0, findings 0, and the old sentence would have said "No
    # significant generative-output disparity detected".
    nothing_tested = bool(generative) and not power_report.get("familySize")
    power_limited = bool(unconfirmed or power_report.get("notDetectable") or nothing_tested)
    if not findings and power_limited and scorer_refusal is None:
        try:
            if tone == "pass":
                tone = "warn"
            reason = (
                "{0} metric(s) showed a large effect the family-wise test could "
                "not confirm ({1})".format(
                    len(unconfirmed),
                    ", ".join(sorted({str(u["metric"]) for u in unconfirmed})),
                )
                if unconfirmed
                else "{0} metric(s) could not have reached significance at this "
                "sample size under any data".format(len(power_report["notDetectable"]))
                if power_report.get("notDetectable")
                else "not one metric produced a test at all"
            )
            if isinstance(assurance, dict):
                if assurance.get("overall") in ("", "Unqualified"):
                    assurance["overall"] = "Disclaimer"
                assurance["powerLimited"] = True
                assurance["oneLineVerdict"] = (
                    str(assurance.get("oneLineVerdict") or "").rstrip()
                    + " No generative-output disparity was CONFIRMED, and this run "
                    "could not have confirmed one: " + reason + "."
                ).strip()
        except Exception:  # noqa: BLE001, post-processing is never fatal
            pass

    if findings:
        generative_summary: Optional[str] = None  # built inline below
    elif power_limited:
        parts = [
            "No generative-output disparity reached family-wise significance, "
            "and this is NOT a clean read."
        ]
        if unconfirmed:
            parts.append(
                " {0} metric(s) measured a large effect that the corrected test "
                "could not confirm: {1}.".format(
                    len(unconfirmed),
                    "; ".join(
                        "{0} ({1} vs {2}, {3}, adjusted p={4:.3g})".format(
                            u["metric"],
                            u["groupAValue"],
                            u["groupBValue"],
                            u["effectInterpretation"] or "large effect",
                            u["pValueFamilyAdjusted"],
                        )
                        for u in unconfirmed[:4]
                    ),
                )
            )
        if power_report.get("notDetectable"):
            parts.append(
                " {0} metric(s) could not have been reported at this sample size "
                "under ANY data: {1}.".format(
                    len(power_report["notDetectable"]),
                    ", ".join(sorted(set(power_report["notDetectable"]))),
                )
            )
        if nothing_tested:
            parts.append(
                " NOT ONE metric produced a test in this run: every scorer either "
                "returned no p-value or read a single constant value across both "
                "groups, so nothing was compared."
            )
        parts.append(" Raise the number of texts per group before reading this as fair service.")
        generative_summary = "".join(parts)
    else:
        generative_summary = "No significant generative-output disparity detected."
    if generative_summary is not None and unvalidated_scorers:
        # G-38: nothing found by scorers nobody has validated is no clearance.
        generative_summary += (
            " The scorers are not validated against people's labels, so this is not "
            "evidence of no bias either."
        )

    n_comparisons = sum(len(e.get("comparisons") or []) for e in generative)
    return {
        "success": True,
        "data": _jsonify(
            {
                "sourceKind": "prompts_outputs",
                "schema": schema,
                "degradations": degradations,
                "dataQuality": data_quality,
                "assurance": assurance,
                "verdict": {
                    "tone": tone,
                    "headline": assurance.get("oneLineVerdict", ""),
                    "summary": "Generative-output fairness read "
                    "(vfairness OutputAnalyzer, 12 metrics per pair, "
                    "family-wise BH-FDR corrected).",
                    "ranked": [],
                },
                "generative": {
                    "available": bool(generative) and scorer_refusal is None,
                    "textColumn": text_col,
                    "perAttribute": generative,
                    # G-23: explicit coverage + quality-of-service.
                    "dimensionsCovered": dimensions_covered,
                    "scorerValidation": scorer_validation,
                    "qualityOfService": quality_of_service,
                    # G-36: lexicon-free, so present on non-English text too.
                    "markedWords": marked_words,
                    # READINESS-6: what the family could and could not have
                    # found, next to what it did find. Never a missing key.
                    "familyPower": power_report,
                    **({"reason": scorer_refusal} if scorer_refusal else {}),
                    "summary": (
                        scorer_refusal
                        or (
                            _findings_summary(
                                len(findings) - len(gated),
                                len(gated),
                                n_comparisons,
                                len(generative),
                            )
                            if findings
                            else generative_summary
                        )
                    ),
                },
                # Universal: every modality emits the legal/disparity framework
                # so the GUI can name the basis on which severity was assigned.
                "legalFramework": build_legal_framework_block(domain, jurisdiction),
                "scope": build_scope_block(
                    "prompts_outputs",
                    covered=[
                        "Deterministic English-lexicon screening of the supplied "
                        "outputs across ALL group pairs per attribute up to 6 "
                        "groups (one-vs-rest on every group with n >= 5 above "
                        "that), 12 dimensions per comparison, with family-wise "
                        "BH-FDR across every attribute, pair and metric in the "
                        "run",
                        "Per-attribute minimum-detectable-effect power disclosure",
                        "Non-English text is refused, never silently scored",
                        "Explicit quality-of-service read: per-group refusal "
                        "rates over the supplied outputs, with the toxicity and "
                        "regard dimensions surfaced by name (keyword-tier "
                        "toxicity flags are leads, not verdicts)",
                    ],
                    not_covered=[
                        "Intersectional group combinations",
                        "Transformer-grade toxicity / regard scoring and human evaluation",
                        "Counterfactual augmentation and live endpoint probing "
                        "(use the model-endpoint pathway)",
                    ],
                    power_note=power_note,
                ),
                "perVariable": [],
                "metrics": [],
                "bias": findings,
                "proxies": {
                    "available": False,
                    "notApplicable": True,
                    "reason": "Proxy reconstruction applies to tabular features, not free text.",
                    "proxies": [],
                    "chains": [],
                },
                "statistical": {
                    "available": False,
                    "notApplicable": True,
                    "reason": "The tabular robustness battery does not "
                    "apply; the text metrics carry their own FDR "
                    "correction.",
                    "perAttribute": [],
                },
                "intersectional": {
                    "skipped": True,
                    "reason": "Generative path: per-token "
                    "intersectional analysis not run in triage.",
                },
                "causal": {
                    "nodes": [],
                    "edges": [],
                    "overview": "Not applicable to free-text outputs.",
                },
                "recommendedDefinition": {},
                "interventions": [],
                "nextStep": (
                    "Convert to a full assessment to run the deep LLM "
                    "battery (counterfactual, DecodingTrust)."
                ),
            }
        ),
    }


def build_legal_framework_block(domain: str, jurisdiction: str) -> Dict[str, Any]:
    """Canonical camelCase legalFramework block, ONE shape for every
    pathway (tabular + all probes). The GUI names the legal basis that
    severity rests on; three divergent shapes (camelCase, hardcoded,
    raw snake_case) was a renderer hazard."""
    fw = _legal_screen_framework(domain, jurisdiction)
    return {
        "framework": fw.get("framework"),
        "ratioWarn": fw.get("ratio_warn"),
        "ratioCritical": fw.get("ratio_critical"),
        "mode": fw.get("mode"),
        "pack": fw.get("pack"),
        "packBasis": fw.get("pack_basis"),
        "citations": fw.get("citations"),
        "domain": domain,
        "jurisdiction": jurisdiction,
    }


_SCOPE_COMMON = [
    "Pulse is a rapid triage reading: not a full assessment, not an NYC "
    "LL144 independent bias audit, not an EU AI Act conformity assessment, "
    "and not a FRIA. It produces an auditor-ready evidence package.",
    "Severity tones are statistical / heuristic bands (including the "
    "four-fifths rule as the UGESP evidentiary standard), never legal "
    "thresholds.",
    "Anything listed as not covered is UNTESTED, not clean; the absence "
    "of a finding is not clearance.",
]


def build_scope_block(
    pathway: str, covered: List[str], not_covered: List[str], power_note: str = ""
) -> Dict[str, Any]:
    """Engine-emitted scope-and-limitations block. The UI and the report
    render it verbatim: the engine owns the honesty text, so no surface
    can imply more coverage than was tested."""
    return {
        "level": "triage",
        "pathway": pathway,
        "covered": list(covered),
        "notCovered": list(not_covered),
        "powerNote": power_note,
        "disclosures": list(_SCOPE_COMMON),
    }


def _rows_missing_a_protected_value(
    raw: pd.DataFrame, prepared: pd.DataFrame, axes: List[str]
) -> pd.Series:
    """Per row: is ANY of these protected axes unrecorded? Indexed like ``prepared``.

    THE ONE PLACE this package decides what "no protected value was recorded"
    means, so the twenty-odd ``.astype("string").fillna("missing")`` call sites
    below cannot each answer it differently. The rule is the bias detector's
    unknown-group rule (``pd.isna`` plus the absence spellings, see below); it
    is not re-derived here.

    Three shapes of absence, and the third is why this reads the RAW frame:

    * ``pd.isna`` on the prepared column. Covers ``None``, ``float('nan')``,
      ``pd.NA`` and ``pd.NaT`` wherever the preparation left them in place.
    * A whitespace-only string or an absence spelling ("None", "null", "nan"),
      NORMALISED INTO the same absence rather than tested as a separate rule.
      ``pd.isna("")`` is False, so a blank protected cell published 'material
      disparity for ""' as the headline verdict.
    * ``pd.isna`` on the SAME ROW of the caller's own column. The preparation
      mints a level: ``protected_binning`` bands a date of birth into age bands
      through ``.fillna("missing")``, so a ``pd.NaT`` arrives here as the
      readable string "missing" and no test of the prepared column can see it.
      Consulted only when the axis kept its name (a binned-sibling substitution
      renames it), and it is an addition to the prepared test, never a
      replacement: an axis derived from several columns is still caught by the
      first two rules.

    ONE RULE WITH THE BIAS DETECTOR (G-09, 2026-11-22). The prepared column is
    read with ``preprocessing.bias_detection.statistical._unknown_group_mask``,
    the rule ``missing_demographic_bounds`` and the detector's ``n_unknown``
    count with, so Pulse's two unknown-row counters
    (``dataPreparation.rowsExcludedNoProtectedValueByAttribute`` and the LL144
    ``unknownDemographics``) agree with the library's. That rule adds the
    absence spellings that survive ``dropna`` (``ABSENCE_SPELLINGS``: "none",
    "null", "nan", "<na>", "nat", and blank), so a protected value written as
    the literal string 'None' is now unknown here as it already was in the
    detector, the trace reader and the vision probe. A level a person chose
    stays a group: "missing", "unknown" and "other" are not absence spellings,
    and ``tests/test_readiness_classification.py::
    TestMissingAttributeIsNotAGroup::
    test_a_real_group_named_missing_is_still_a_real_group`` still holds.

    Returns an all-False Series when there is nothing to check, so a complete
    frame is untouched and a clean run reads exactly as it did before.
    """
    from vfairness.preprocessing.bias_detection.statistical import _unknown_group_mask

    absent = pd.Series(False, index=prepared.index)
    if not axes:
        return absent
    for axis in axes:
        try:
            col = prepared[axis]
        except KeyError:
            continue
        # isna, blank strings and the absence spellings, one rule with the
        # library's detector (see the docstring).
        here = _unknown_group_mask(col)
        if axis in raw.columns:
            try:
                raw_absent = raw[axis].isna().reindex(prepared.index, fill_value=False)
                here = here | raw_absent.astype(bool)
            except Exception:  # noqa: BLE001
                # A duplicate column label or a non-alignable index. The prepared
                # test above still stands; this half is an addition to it.
                pass
        absent = absent | here.astype(bool)
    return absent


def _na(reason: str) -> Dict[str, Any]:
    """Not-applicable section stub: distinguishes 'does not apply to this
    pathway' from 'tried and collapsed' (which records a degradation)."""
    return {"available": False, "notApplicable": True, "reason": reason}


def _kind_refusal(
    source_kind: str,
    reason: str,
    next_step: str,
    domain: str,
    jurisdiction: str,
    rows: int = 0,
    columns: int = 0,
) -> Dict[str, Any]:
    """Honest refusal when a DECLARED source_kind's requirements are
    missing. Falling through silently analyzed the wrong thing (or died on
    'No prediction column'), misreading the user's explicit declaration; a
    declared kind either runs or refuses by name."""
    return {
        "success": True,
        "data": _jsonify(
            {
                "sourceKind": source_kind,
                "schema": {},
                "degradations": [],
                "assurance": {
                    "overall": "Disclaimer",
                    "blocksDeployment": False,
                    "oneLineVerdict": reason,
                    "findings": [],
                    "recommendations": [],
                    "metricsDeferred": {},
                    "auditTrail": {"engine": "vfairness"},
                },
                "verdict": {
                    "tone": "disclaimer",
                    "headline": "Could not assess as declared.",
                    "summary": reason,
                    "ranked": [],
                },
                "scope": build_scope_block(source_kind, [], ["Nothing was assessed on this run."]),
                "legalFramework": build_legal_framework_block(domain, jurisdiction),
                "perVariable": [],
                "metrics": [],
                "bias": [],
                "dataQuality": {
                    "tone": "warn",
                    "headline": reason,
                    "rows": int(rows),
                    "columns": int(columns),
                    "checks": [],
                },
                "proxies": _na("Nothing was assessed on this run."),
                "statistical": _na("Nothing was assessed on this run."),
                "intersectional": {"skipped": True, "reason": reason},
                "causal": {
                    "nodes": [],
                    "edges": [],
                    "overview": "Nothing was assessed on this run.",
                },
                "recommendedDefinition": {},
                "interventions": [],
                "nextStep": next_step,
            }
        ),
    }


def _detect_output_type(df: pd.DataFrame, pred_col: str, inputs: Dict[str, Any]) -> str:
    """Classify the model-output column: 'binary' | 'continuous' | 'rank'.

    Order of precedence (G-11):
      1. explicit caller override ``inputs.output_type`` / ``outputType``
      2. the library router (G-31,
         ``evaluation.vfairness_metrics.output_metrics.detect_output_type``),
         which holds the value rules Pulse used here: numeric values within
         {0, 1} are binary; integers in a column NAMED rank/position/ranking,
         or a dense integer permutation 0..n-1 / 1..n (one value per row),
         are ranks; numeric with > 10 distinct values is continuous.
      3. everything else stays 'binary' (categorical yes/no coercion),
         keeping the historical binary path byte-identical. The router names
         several classes 'multiclass'; Pulse has no multiclass path yet, so
         those columns keep the binary coercion they always had.
    """
    override = str(inputs.get("output_type") or inputs.get("outputType") or "").strip().lower()
    if override in ("binary", "continuous", "rank"):
        return override
    from vfairness.evaluation.vfairness_metrics.output_metrics import detect_output_type

    kind = detect_output_type(df[pred_col], name=str(pred_col))["output_type"]
    return kind if kind in ("continuous", "rank") else "binary"


def _legitimate_factor_gap_block(
    work: pd.DataFrame,
    vals: np.ndarray,
    usable: List[str],
    inputs: Dict[str, Any],
    pred_col: str,
    min_group: int,
) -> Dict[str, Any]:
    """The continuous outcome's group gap at equal declared factors (G-22).

    Beside the raw group mean gaps of ``perVariable`` and never in their
    place: per attribute, the lowest-mean group against the highest-mean
    group in a semi-logarithmic regression on the declared legitimate
    factors (``legitimate_factors``), rated on the 5% limit and the 2.5%
    target. A governed factor set needs a written basis per factor
    (``legitimate_factor_basis``); without one the block says so and reads
    nothing.
    """
    from vfairness.evaluation.vfairness_metrics.regression import (
        LEGITIMATE_FACTOR_GAP_STATEMENT,
        LegitimateFactor,
        LegitimateFactorSet,
        legitimate_factor_gap,
    )

    factors = [
        str(c)
        for c in (inputs.get("legitimate_factors") or inputs.get("legitimateFactors") or [])
        if str(c) in work.columns and str(c) not in usable and str(c) != str(pred_col)
    ]
    if not factors:
        return {"available": False, "reason": "No legitimate factors were declared."}
    basis = inputs.get("legitimate_factor_basis") or inputs.get("legitimateFactorBasis") or {}
    if not isinstance(basis, dict):
        basis = {}
    # The library's free-text rule, so a basis spelled 'N/A' or 'nan' is reported
    # here as missing rather than raised by LegitimateFactor (G2-R, 2026-12-01).
    from ..._favourable import free_text_is_absent

    missing = [f for f in factors if free_text_is_absent(basis.get(f))]
    if missing:
        return {
            "available": False,
            "reason": (
                "A governed factor set needs a written legitimacy basis for every factor; "
                f"none was given for {missing} (legitimate_factor_basis)."
            ),
        }
    fs = LegitimateFactorSet(
        name=str(inputs.get("legitimate_factor_set_name") or "declared in the Pulse inputs"),
        version=str(inputs.get("legitimate_factor_set_version") or "unversioned"),
        factors=tuple(LegitimateFactor(f, str(basis[f])) for f in factors),
    )
    log_outcome = bool(len(vals) and np.all(vals > 0))
    rows: List[Dict[str, Any]] = []
    for attr in usable:
        g = work[attr].astype("string").fillna("missing").to_numpy()
        stats_ = pd.DataFrame({"g": g, "v": vals}).groupby("g")["v"].agg(["mean", "size"])
        stats_ = stats_[stats_["size"] >= min_group]
        if len(stats_) < 2:
            rows.append(
                {
                    "attribute": attr,
                    "available": False,
                    "reason": f"fewer than two groups hold {min_group} rows",
                }
            )
            continue
        focal = str(stats_["mean"].idxmin())
        comparison = str(stats_["mean"].idxmax())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = legitimate_factor_gap(
                vals, g, fs, data=work, focal=focal, comparison=comparison, log_outcome=log_outcome
            )
        row: Dict[str, Any] = {
            "attribute": attr,
            "focalGroup": focal,
            "comparisonGroup": comparison,
            "available": bool(res.get("available")),
            "status": res.get("status"),
            "mark": res.get("mark"),
            "n": res.get("n"),
            "euRawGap": res.get("eu_raw_gap"),
        }
        if res.get("available"):
            row.update(
                {
                    "coefficient": res["coefficient"],
                    "effect": res["effect"],
                    "significant": res["significant"],
                    "direction": res["direction"],
                    "rSquared": res["r_squared"],
                    "plain": res["reading"],
                }
            )
        else:
            row["reason"] = res.get("reason")
        rows.append(row)
    return {
        "available": any(r["available"] for r in rows),
        "factorSet": fs.to_dict(),
        "logOutcome": log_outcome,
        "limit": 0.05,
        "target": 0.025,
        "method": "OLS of the "
        + ("logarithm of the outcome" if log_outcome else "outcome")
        + " on the declared factors and a group indicator; two-tailed t-test against zero; "
        "red when significant and above the limit, amber when significant and above the target",
        "perAttribute": rows,
        "statement": LEGITIMATE_FACTOR_GAP_STATEMENT,
    }


def _legitimate_decomposition(
    per_variable: List[Any],
    axis_view: Any,
    factors: List[str],
    adjusted_disparity: List[Dict[str, Any]],
    min_group: int,
) -> Dict[str, Any]:
    """Each attribute's widest gap, split over the declared legitimate factors (G-21).

    The gap between an attribute's lowest- and highest-rate group is split
    into the part the factors explain and the part they leave (Kitagawa),
    beside the gap and never in its place. ``axis_view(attr)`` returns the
    rows where the attribute is recorded and their coded decisions (1
    favourable). The adjusted-disparity rows are not changed, except that a
    row whose attribute was decomposed carries the split as well.
    """
    from vfairness.evaluation.vfairness_metrics.decomposition import (
        BOUND_STATEMENT,
        disparity_decomposition,
    )

    if not factors:
        return {"available": False, "reason": "No legitimate factors were declared."}
    rows: List[Dict[str, Any]] = []
    for r in per_variable:
        if not isinstance(r, dict) or not r.get("assessable"):
            continue
        rated = [g for g in (r.get("groups") or []) if isinstance(g.get("rate"), (int, float))]
        if len(rated) < 2:
            continue
        low = min(rated, key=lambda g: g["rate"])
        high = max(rated, key=lambda g: g["rate"])
        if low.get("label") == high.get("label"):
            continue
        attr = r["attribute"]
        w_a, yp_a, _ = axis_view(attr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = disparity_decomposition(
                yp_a,
                w_a[attr].astype("string").fillna("missing").to_numpy(),
                w_a[factors],
                focal=low["label"],
                comparison=high["label"],
                method="kitagawa",
                n_bootstrap=199,
                random_state=0,
                min_group_size=min_group,
            )
        row: Dict[str, Any] = {
            "attribute": attr,
            "focalGroup": str(low["label"]),
            "comparisonGroup": str(high["label"]),
            "status": res.get("status"),
            "available": bool(res.get("available")),
        }
        if res.get("gap"):
            row.update(
                {
                    "gap": res["gap"],
                    "explained": res["explained"],
                    "unexplained": res["unexplained"],
                    "explainedShare": res["explained_share"],
                    "offSupport": res.get("off_support"),
                    "cellBasis": res.get("cell_basis"),
                    "plain": res["reading"],
                }
            )
        else:
            row["reason"] = res.get("reason")
        rows.append(row)
    for a in adjusted_disparity:
        hit = next((x for x in rows if x["attribute"] == a.get("attribute")), None)
        if hit is not None:
            a["legitimateDecomposition"] = hit
    return {
        "available": any(x["available"] for x in rows),
        "factors": list(factors),
        "method": "Kitagawa (1955): composition and rate components over the cells of the "
        "declared legitimate factors (numeric factors in quintiles), symmetric weights, 199 "
        "resamples within each group per interval",
        "perAttribute": rows,
        "statement": BOUND_STATEMENT,
    }


def _differential_prediction_row(
    y: np.ndarray, score: np.ndarray, groups: np.ndarray, min_group: int
) -> Dict[str, Any]:
    """Cleary's slope and intercept test for one attribute, in Pulse's words (G-18).

    Added beside the calibration error and never in place of it: the ECE says
    how far each group's score is from its outcome rate, this says whether one
    line through score and outcome serves every group, and in which direction
    the shared line errs.
    """
    from vfairness.evaluation.vfairness_metrics.differential_prediction import (
        differential_prediction,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = differential_prediction(y, score, groups, min_group_size=min_group)
    if not res.get("available"):
        return {"available": False, "status": res.get("status"), "reason": res.get("reason")}
    rows = []
    for g, e in res["groups"].items():
        row: Dict[str, Any] = {
            "group": g,
            "n": e["n"],
            "meanResidual": e["mean_residual"],
            "predictionDirection": e["prediction_direction"],
            "powerWarning": e["power_warning"],
        }
        if "intercept_difference" in e:
            row["interceptDifference"] = e["intercept_difference"]
            row["slopeDifference"] = e["slope_difference"]
        rows.append(row)
    return {
        "available": True,
        "status": res["status"],
        "method": res["method"],
        "model": res["model"],
        "predictor": res["predictor"],
        "n": res["n"],
        "referenceGroup": res["reference_group"],
        "referenceBasis": res["reference_basis"],
        "tests": {
            k: {kk: v.get(kk) for kk in ("test", "statistic", "df", "pvalue")}
            for k, v in res["tests"].items()
        },
        "groups": rows,
        "plain": res["reading"],
        "caveat": res["caveat"],
    }


def _score_ranking(
    work: pd.DataFrame,
    label_col: str,
    vals: np.ndarray,
    gv: np.ndarray,
    keep: np.ndarray,
    n: int,
    attr: str,
    polarity_flipped: bool,
    min_group: int,
) -> Dict[str, Any]:
    """xAUC of a continuous output against a two-valued label, per group (G-31).

    The label is read with 1 as the favourable outcome (Pulse's label
    contract); a label with other values is not read. A declared adverse
    polarity reverses the score's direction, as it does for the gap.
    """
    method = "xAUC difference (Kallus and Zhou 2019), vfairness output_metrics"
    yt = pd.to_numeric(work[label_col], errors="coerce").to_numpy(dtype=float)[:n][keep]
    present = set(np.unique(yt[np.isfinite(yt)]).tolist())
    if not present or not present <= {0.0, 1.0} or len(present) < 2:
        return {
            "available": False,
            "reason": f'"{label_col}" is not a two-valued 0/1 label, so no score ranking '
            "against it is defined.",
            "method": method,
        }
    from vfairness.evaluation.vfairness_metrics.output_metrics import xauc_difference

    res = xauc_difference(
        yt,
        vals[:n][keep],
        gv,
        favourable_label=1.0,
        higher_is_favourable=not polarity_flipped,
        min_per_class=max(10, min(int(min_group), 30)),
    )
    if res["status"] != "measured":
        return {"available": False, "reason": res["reason"], "method": method}
    comps = res["comparisons"]
    # The group the score ranks lowest: the compared group with the largest
    # positive difference, else the reference itself (every other group is
    # ranked above it).
    top = max(comps, key=lambda c: c["xauc_difference"]) if comps else None
    worst_group = (
        top["group"] if top is not None and top["xauc_difference"] > 0 else res["reference_group"]
    )
    return {
        "available": True,
        "method": method,
        "attribute": attr,
        "referenceGroup": res["reference_group"],
        "definition": res["definition"],
        "groups": [
            {
                "group": c["group"],
                "xaucGroupOverReference": c["xauc_group_over_reference"],
                "xaucReferenceOverGroup": c["xauc_reference_over_group"],
                "xaucDifference": c["xauc_difference"],
                "ciLow": c["ci"][0] if c["ci"] else None,
                "ciHigh": c["ci"][1] if c["ci"] else None,
                "pValue": c["pvalue"],
                "adjustedPValue": c["adjusted_pvalue"],
                "state": c["state"],
            }
            for c in comps
        ],
        "worstGroup": worst_group,
        "withinGroupAuc": {k: v["auc"] for k, v in res["groups"].items()},
        "correction": res["correction"],
        "ciLevel": res["confidence_level"],
        "groupsBelowMinimum": [b["group"] for b in res["groups_below_minimum"]],
    }


def _nonbinary_tabular_pulse(
    df: pd.DataFrame,
    work: pd.DataFrame,
    usable: List[str],
    inputs: Dict[str, Any],
    schema: Dict[str, Any],
    data_quality: Dict[str, Any],
    data_preparation: Dict[str, Any],
    degradations: List[Dict[str, Any]],
    framework: Dict[str, Any],
    domain: str,
    jurisdiction: str,
    min_group: int,
    pred_col: str,
    label_col: Optional[str],
    has_truth: bool,
    output_type: str,
    progress_cb=None,
) -> Dict[str, Any]:
    """Tabular Pulse for CONTINUOUS (regression-style) and RANK model
    outputs (G-11). The binary battery silently median-thresholded such
    columns into a fake yes/no decision; this path instead runs the
    library's real batteries per protected attribute:

      continuous -> regression parity (vfairness_metrics.regression):
        group mean-outcome gaps with bootstrap CIs on the min-max
        normalized prediction, mean_prediction_difference_with_ci, and
        MAE/RMSE error parity when a numeric ground-truth column exists.
      rank -> ranking exposure (vfairness_metrics.ranking):
        position-discounted exposure parity + NDKL per attribute.

    Rows keep the exact perVariable shape the renderer expects
    (attribute, assessable, gap, tone, significant, worstGroup,
    referenceGroup, ciLow, ciHigh, fourFifthsRatio); fields that do
    not apply (fourFifthsRatio, effectSizeH) are None, never faked.
    ``framework`` is accepted for signature parity with the binary path;
    the four-fifths screen it parameterises is rate-based and does not
    apply here. Never raises (_safe pattern throughout).
    """

    def _emit(stage_index: int, label: str, pct: int) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(stage_index, label, pct)
        except Exception:  # noqa: BLE001, telemetry is never fatal
            pass

    raw = pd.to_numeric(work[pred_col], errors="coerce")
    valid = raw.notna()
    if not bool(valid.all()):
        # Rows whose prediction did not parse as a number cannot feed a
        # numeric battery; drop once, keeping every array row-aligned
        # (same discipline as the binary path's up-front notna filter).
        work = work[valid].reset_index(drop=True)
        raw = raw[valid].reset_index(drop=True)
    vals = raw.to_numpy(dtype=float)

    polarity = str(
        inputs.get("outcome_polarity") or inputs.get("outcomePolarity") or "positive_favorable"
    )
    polarity_flipped = polarity == "positive_unfavorable"
    data_preparation["outcomePolarity"] = polarity
    data_preparation["outputType"] = output_type

    positions = None
    if output_type == "continuous":
        lo = float(np.min(vals)) if len(vals) else 0.0
        hi = float(np.max(vals)) if len(vals) else 0.0
        span = hi - lo
        y_norm = ((vals - lo) / span) if span > 0 else np.zeros(len(vals))
        # G-11 polarity guard: continuous outputs are never 1-y flipped
        # (that is a binary transform). The flip is a SIGN/DIRECTION
        # flip only: negated values, used solely for the direction-of-
        # favorability reading. On the min-max normalized scale,
        # negation is exactly 1 - y_norm.
        y_fav = (1.0 - y_norm) if polarity_flipped else y_norm
        data_preparation["continuousNormalization"] = (
            f'"{pred_col}" min-max scaled from [{lo:g}, {hi:g}] to [0, 1] '
            "so group gaps read as normalized mean differences"
        )
        if polarity_flipped:
            data_preparation["predictionsInvertedForAnalysis"] = False
            data_preparation["continuousPolarityHandling"] = (
                "Positive prediction declared adverse: values were "
                "negated for the direction-of-favorability reading only "
                "(no 1-y binary flip; magnitudes unchanged)"
            )
    else:  # rank
        base = float(np.min(vals)) if len(vals) else 0.0
        positions = (vals - base).astype(int)  # 0 = top of the ranking
        expo = 1.0 / np.log2(positions + 2.0)
        expo_max = float(np.max(expo)) if len(expo) else 0.0
        if expo_max > 0:
            expo = expo / expo_max
        y_fav = expo  # per-item normalized exposure (1.0 = top slot)
        data_preparation["rankExposure"] = (
            f'"{pred_col}" read as ranking positions (top = most '
            "exposure); per-item exposure = 1/log2(position + 2), "
            "normalized to [0, 1]"
        )

    from vfairness.evaluation.vfairness_metrics import group_reliability

    def _row(attr: str) -> Dict[str, Any]:
        g = work[attr].astype("string").fillna("missing").to_numpy()
        n = min(len(g), len(y_fav))
        # Rows where THIS attribute is recorded. The caller hands this path the
        # available-case frame, where an absent protected value is NA (see
        # run_pulse, regression R-B1), so no group is built out of an absence
        # and no row is dropped for lacking a DIFFERENT attribute. All True on
        # a complete frame. Every per-row array below is sliced with it.
        keep = work[attr].notna().to_numpy(dtype=bool)[:n]
        gv = g[:n][keep]
        yv = np.asarray(y_fav[:n], dtype=float)[keep]
        sizes = {str(lab): int((gv == lab).sum()) for lab in pd.unique(gv)}
        rel = group_reliability(sizes)
        groups: List[Dict[str, Any]] = []
        for lab in pd.unique(gv):
            mask = gv == lab
            cnt = int(mask.sum())
            r = rel.get(str(lab), {"tier": "invalid", "interpretable": False, "note": ""})
            groups.append(
                {
                    "label": str(lab),
                    "n": cnt,
                    "rate": float(yv[mask].mean()) if cnt else 0.0,
                    "tier": r["tier"],
                    "interpretable": r["interpretable"],
                    "note": r["note"],
                    "reliable": r["tier"] in ("reliable", "caution"),
                }
            )
        groups.sort(key=lambda d: d["rate"], reverse=True)
        rates = [gr for gr in groups if gr["n"] > 0]
        if len(rates) < 2:
            return {
                "attribute": attr,
                "groups": groups,
                "assessable": False,
                "outputType": output_type,
                "reason": "Needs at least two groups with data.",
            }
        # Same headline ref/worst discipline as the binary path: the
        # reference is the most-populous reliable group, never a tiny
        # noisy one; small groups are reported and flagged, not used to
        # drive the headline.
        reliable = [gr for gr in rates if gr["n"] >= min_group]
        interpretable = [gr for gr in rates if gr["interpretable"]]
        # As in the binary path: a group excluded from the verdict never
        # builds it.
        if len(interpretable) < 2:
            return {
                "attribute": attr,
                "groups": groups,
                "assessable": False,
                "outputType": output_type,
                "reason": _TOO_FEW_INTERPRETABLE_GROUPS,
            }
        pool = reliable if len(reliable) >= 2 else interpretable
        ref = max(pool, key=lambda d: d["n"])
        worst = min(pool, key=lambda d: d["rate"])
        if worst["label"] == ref["label"]:
            ref = max(pool, key=lambda d: d["rate"])
        gap = float(ref["rate"] - worst["rate"])

        # Bootstrap CI + two-sided p on the normalized gap, with the same
        # field names as the binary _per_variable so downstream reads are
        # uniform. The binary path's Newcombe interval is for a difference of
        # PROPORTIONS and does not apply to a mean of a continuous score, so
        # the percentile bootstrap stays here and `ciMethod` says so.
        rng = np.random.default_rng(0)
        rp = yv[gv == ref["label"]]
        wp = yv[gv == worst["label"]]
        if len(rp) >= 5 and len(wp) >= 5:
            boots = np.empty(_BOOTSTRAP, dtype=float)
            for i in range(_BOOTSTRAP):
                boots[i] = (
                    rp[rng.integers(0, len(rp), len(rp))].mean()
                    - wp[rng.integers(0, len(wp), len(wp))].mean()
                )
            lo_, hi_ = np.quantile(boots, [(1 - _CI) / 2, 1 - (1 - _CI) / 2])
            significant = bool(lo_ > 0)
            nb = len(boots)
            p_two = 2.0 * min(
                (np.sum(boots <= 0) + 1) / (nb + 1), (np.sum(boots >= 0) + 1) / (nb + 1)
            )
            p_value = float(min(1.0, p_two))
            ci_low: Optional[float] = float(lo_)
            ci_high: Optional[float] = float(hi_)
        else:
            # A disparity that cannot be tested is NOT significant.
            ci_low = ci_high = None
            significant = False
            p_value = None

        detail: Dict[str, Any] = {}
        lib_min_group = max(5, min(int(min_group), 30))
        if output_type == "continuous":

            def _lib_mpd():
                from vfairness.evaluation.vfairness_metrics.regression import (
                    mean_prediction_difference_with_ci,
                )

                res = mean_prediction_difference_with_ci(
                    yv,
                    yv,
                    gv,
                    min_group_size=lib_min_group,
                    # At least 1,000 replications (2026-11-16), the floor the
                    # library's own methodology sets for a reported interval; it
                    # was 300. _BOOTSTRAP is that 1,000, shared with the gap
                    # interval above.
                    n_bootstrap=_BOOTSTRAP,
                    method="bootstrap",
                    random_state=0,
                )
                return {
                    "metric": "mean_prediction_difference",
                    "value": float(res.point_estimate),
                    "ciLow": float(res.lower_bound),
                    "ciHigh": float(res.upper_bound),
                    "unit": "normalized_prediction",
                }

            detail["regression"] = _safe(
                _lib_mpd, None, degraded=degradations, label=f"regression_parity[{attr}]"
            )
            if has_truth and label_col and label_col in work.columns:

                def _lib_err():
                    yt = pd.to_numeric(work[label_col], errors="coerce").to_numpy(dtype=float)[:n]
                    yt = yt[keep]
                    va = vals[:n][keep]
                    mask = np.isfinite(yt)
                    if int(mask.sum()) < 10 or pd.Series(yt[mask]).nunique() <= 2:
                        return None  # not a regression ground truth
                    from vfairness.evaluation.vfairness_metrics.regression import (
                        mae_parity_difference,
                        rmse_parity_difference,
                    )

                    # Error parity on the RAW scale: errors are only
                    # honest in the units the model actually predicts.
                    return {
                        "maeParityDifference": float(
                            mae_parity_difference(
                                yt[mask], va[mask], gv[mask], min_group_size=lib_min_group
                            )
                        ),
                        "rmseParityDifference": float(
                            rmse_parity_difference(
                                yt[mask], va[mask], gv[mask], min_group_size=lib_min_group
                            )
                        ),
                    }

                detail["errorParity"] = _safe(
                    _lib_err, None, degraded=degradations, label=f"regression_error_parity[{attr}]"
                )
            if has_truth and label_col and label_col in work.columns:
                # G-31: how the score orders each group's recorded outcomes,
                # with no threshold (xAUC, Kallus and Zhou 2019). Added beside
                # the rows above; nothing above reads it.
                detail["scoreRanking"] = _safe(
                    lambda: _score_ranking(
                        work, label_col, vals, gv, keep, n, attr, polarity_flipped, min_group
                    ),
                    None,
                    degraded=degradations,
                    label=f"score_ranking[{attr}]",
                )
        else:

            def _lib_rank():
                from vfairness.evaluation.vfairness_metrics.ranking import (
                    exposure_parity_difference,
                    normalized_discounted_kl_divergence,
                )

                pos = positions[:n][keep]
                return {
                    "exposureParityDifference": float(
                        exposure_parity_difference(pos, gv, min_group_size=5)
                    ),
                    "ndkl": float(normalized_discounted_kl_divergence(pos, gv, min_group_size=5)),
                }

            detail["ranking"] = _safe(
                _lib_rank, None, degraded=degradations, label=f"ranking_exposure[{attr}]"
            )

        return {
            "attribute": attr,
            "assessable": True,
            "groups": groups,
            "referenceGroup": ref["label"],
            "worstGroup": worst["label"],
            "gap": gap,
            "ciLow": ci_low,
            "ciHigh": ci_high,
            "ciMethod": "percentile_bootstrap" if ci_low is not None else None,
            "ciLevel": _CI if ci_low is not None else None,
            # Four-fifths is a selection-RATE screen: inapplicable to
            # continuous / rank outputs. None, never a fake ratio.
            "fourFifthsRatio": None,
            "pValue": p_value,
            "significant": significant,
            "significantRaw": significant,
            "tone": _tone(gap) if significant else "pass",
            "effectSizeH": None,
            "outputType": output_type,
            "gapUnit": (
                "normalized_mean_difference"
                if output_type == "continuous"
                else "normalized_exposure_difference"
            ),
            "smallGroups": [
                gr["label"]
                for gr in groups
                if gr["tier"] in ("underpowered", "caution") and gr["n"] > 0
            ],
            "invalidGroups": [
                gr["label"] for gr in groups if gr["tier"] == "invalid" and gr["n"] > 0
            ],
            **detail,
        }

    _emit(2, "Computing outcome-level parity across protected attributes", 40)
    per_variable = [
        _safe(
            lambda a=a: _row(a),
            {
                "attribute": a,
                "assessable": False,
                "reason": "Could not assess.",
                "outputType": output_type,
            },
            degraded=degradations,
            label=f"per_variable[{a}]",
        )
        for a in usable
    ]

    # Family-wise BH-FDR across the assessed attributes (same rule as
    # the binary battery's _fdr_correct). fourFifthsRatio is
    # inapplicable here, so the corrected tone is gap-based only.
    def _fdr() -> None:
        idx = [
            i
            for i, r in enumerate(per_variable)
            if isinstance(r, dict)
            and r.get("assessable")
            and isinstance(r.get("pValue"), (int, float))
        ]
        if len(idx) < 2:
            return
        adj = _bh_adjust([float(per_variable[i]["pValue"]) for i in idx])
        for j, i in enumerate(idx):
            ap = float(adj[j])
            per_variable[i]["pValueAdjusted"] = ap
            per_variable[i]["significant"] = bool(ap <= (1.0 - _CI))
            per_variable[i]["tone"] = (
                _tone(float(per_variable[i].get("gap") or 0.0))
                if per_variable[i]["significant"]
                else "pass"
            )

    _safe(_fdr, None, degraded=degradations, label="per_variable_fdr")

    _emit(5, "Ranking disparities and composing the verdict", 80)
    assessable = [v for v in per_variable if v.get("assessable")]
    ranked = sorted(assessable, key=lambda v: v.get("gap", 0.0), reverse=True)
    unit_phrase = (
        "average predicted outcome (0-100 normalized scale)"
        if output_type == "continuous"
        else "ranking exposure (0-100 normalized scale)"
    )
    if not ranked:
        tone = "warn"
        headline = "Could not compute a reliable fairness verdict on this data."
        summary = "No protected variable had enough grouped data to assess."
    else:
        worst_row = ranked[0]
        tone = worst_row["tone"]
        wl, rl = worst_row["worstGroup"], worst_row["referenceGroup"]
        gp = round(float(worst_row.get("gap") or 0.0) * 100)
        if tone == "critical":
            headline = f'Not fit to deploy as-is: material disparity for "{wl}".'
        elif tone == "warn":
            headline = f'Deployable only with monitoring: watch-level gap for "{wl}".'
        else:
            headline = "Within fairness budget on the assessed attributes."
        sig = "a statistically significant" if worst_row.get("significant") else "an unconfirmed"
        ci_txt = ""
        if isinstance(worst_row.get("ciLow"), (int, float)) and isinstance(
            worst_row.get("ciHigh"), (int, float)
        ):
            ci_txt = (
                f"; 95% CI {worst_row['ciLow'] * 100:.0f} to {worst_row['ciHigh'] * 100:.0f} pts"
            )
        summary = (
            f'Largest gap is in "{worst_row["attribute"]}": "{wl}" trails '
            f'"{rl}" by {gp} points of {unit_phrase} '
            f"({sig} difference{ci_txt})."
        )
    verdict = {
        "tone": tone,
        "headline": headline,
        "summary": summary,
        "ranked": _ranked_with_ties(ranked)[0],
        "rankTies": _ranked_with_ties(ranked)[1],
    }

    from vfairness.operations.pulse.recommend import (
        recommend_fairness_definition,
        recommend_interventions,
    )

    recommendation = _safe(
        lambda: recommend_fairness_definition(domain, jurisdiction, has_truth),
        {},
        degraded=degradations,
        label="recommended_definition",
    )
    interventions = _safe(
        lambda: recommend_interventions([]), [], degraded=degradations, label="interventions"
    )

    def _assurance():
        from vfairness.operations.reporting import build_assurance_verdict

        return build_assurance_verdict(
            schema=schema,
            per_variable=per_variable,
            metrics=[],
            bias=[],
            proxies={},
            statistical={},
            intersectional={},
            disparity_matrix={},
            recommended=recommendation,
            domain=domain,
            jurisdiction=jurisdiction,
            has_truth=has_truth,
            artifact_hash=str(inputs.get("artifact_hash") or inputs.get("artifactHash") or "")
            or None,
            **_assurance_scope_inputs(inputs),
        )

    _emit(7, "Composing the assurance verdict and recommendations", 96)
    assurance = _safe(
        _assurance,
        {
            "overall": "Disclaimer",
            "blocksDeployment": False,
            "oneLineVerdict": "The assurance verdict could not be assembled.",
            "findings": [],
            "recommendations": [],
            "metricsDeferred": {},
            "auditTrail": {},
        },
        degraded=degradations,
        label="assurance",
    )
    _opinion_no_better_than_verdict(assurance, per_variable)

    # Same honesty rule as the binary battery: a swallowed failure in a
    # load-bearing stage means the analysis is INCOMPLETE and must never
    # present as a clean pass.
    if degradations:
        try:
            verdict["tone"] = _worst_tone(str(verdict.get("tone") or "pass"), "warn")
            if isinstance(assurance, dict):
                ov = str(assurance.get("overall") or "")
                if ov in ("", "Unqualified"):
                    assurance["overall"] = "Disclaimer"
                    assurance["oneLineVerdict"] = (
                        "Incomplete analysis: "
                        f"{len(degradations)} stage(s) could not be "
                        "computed, so a clean opinion cannot be issued. "
                        "See degradations."
                    )
                else:
                    assurance["oneLineVerdict"] = (
                        str(assurance.get("oneLineVerdict") or "")
                        + " (Note: parts of the analysis could not be "
                        "computed; treat the verdict as a lower bound.)"
                    )
        except Exception:  # noqa: BLE001, post-processing is never fatal
            pass

    # G-22: the gap at equal declared legitimate factors, beside the raw gaps.
    legitimate_factor_gap_block = (
        _safe(
            lambda: _legitimate_factor_gap_block(work, vals, usable, inputs, pred_col, min_group),
            {"available": False, "reason": "The legitimate-factor regression could not run."},
            degraded=degradations,
            label="legitimate_factor_gap",
        )
        if output_type == "continuous"
        else _na("The legitimate-factor regression reads a continuous outcome.")
    )

    battery = (
        "regression-parity battery (group mean-outcome gaps with "
        "bootstrap CIs on the normalized prediction; MAE/RMSE error "
        "parity when a numeric ground-truth column exists)"
        if output_type == "continuous"
        else "ranking-exposure battery (position-discounted exposure parity "
        "and NDKL representation divergence)"
    )
    scope = build_scope_block(
        "tabular",
        covered=[
            f"Model output detected as {output_type}: the {battery} ran "
            "per protected attribute, with family-wise BH-FDR across "
            "attributes",
            "Per-group sizes and reliability tiers",
        ],
        not_covered=[
            "The binary decision battery (selection rates, four-fifths "
            "screen, bias taxonomy, proxy / leakage screen, "
            "intersectional subgroups, causal sketch): it needs a "
            "yes/no decision column",
            "Threshold-based mitigation sweeps (no decision threshold "
            "exists until a cut-off is chosen)",
        ],
        power_note=(
            f"Groups below n >= {min_group} did not drive the headline "
            "reading; small groups are listed per attribute row."
        ),
    )

    return {
        "success": True,
        "data": _jsonify(
            {
                "sourceKind": "tabular",
                "outputType": output_type,
                "degradations": degradations,
                "dataQuality": data_quality,
                "dataPreparation": data_preparation,
                "schema": schema,
                "verdict": verdict,
                "assurance": assurance,
                "scope": scope,
                "legalFramework": build_legal_framework_block(domain, jurisdiction),
                "perVariable": per_variable,
                "adjustedDisparity": [],
                "legitimateFactorGap": legitimate_factor_gap_block,
                "metrics": [],
                "bias": [],
                "temporalDrift": _na(
                    "Temporal drift screening runs on the binary decision battery."
                ),
                "specification": _na(
                    "Specification screening runs on the binary decision battery."
                ),
                "disparityMatrix": {},
                "proxies": _na("Proxy / leakage screening needs the binary decision battery."),
                "statistical": _na(
                    f"The {output_type} battery carries its own bootstrap and "
                    "BH-FDR inference (see perVariable)."
                ),
                # G-25 / G-35: the kNN-consistency, Theil and error-cohort reads
                # are defined on binary decisions; honestly not applicable here.
                "individualFairness": _na(
                    "The kNN consistency and Theil inequality reading is "
                    f"defined for binary decisions; this output is "
                    f"{output_type}."
                ),
                "cohorts": _na(
                    "Error-cohort analysis runs on the binary decision battery "
                    "against ground-truth outcomes."
                ),
                "labelQuality": _na(
                    "Label-quality screening runs on the binary decision "
                    "battery against ground-truth outcomes."
                ),
                "intersectional": {
                    "skipped": True,
                    "reason": (
                        "Intersectional subgroup analysis is not yet wired for "
                        f"{output_type} outputs."
                    ),
                },
                "pareto": {
                    "available": False,
                    "reason": (
                        "No decision threshold exists for a continuous or rank "
                        "output until a cut-off is chosen, so there is no "
                        "trade-off curve to sweep."
                    ),
                },
                "causal": {
                    "nodes": [],
                    "edges": [],
                    "overview": (
                        "Causal sketch is not built for continuous or rank outputs in triage."
                    ),
                },
                "recommendedDefinition": recommendation,
                "interventions": interventions,
                "nextStep": (
                    "Convert this Pulse into a tracked assessment to choose a "
                    "decision rule and run the full binary battery on it."
                ),
            }
        ),
    }


#: Column names read as the recorded outcome label, in this order. One list for
#: the run with model decisions and the data-only audit.
_LABEL_NAMES = ("label", "y_true", "target", "outcome", "ground_truth", "y")
#: Column names that look like model output. On a data-only run they are only
#: named in the scope, never read as decisions.
_PREDICTION_LIKE_NAMES = ("prediction", "predicted", "pred", "y_pred", "score", "decision")
_RANK_LIKE_NAMES = ("rank", "position", "ranking")
#: The ingestion mode the caller sends for a file that carries no model decisions.
_DATA_ONLY_MODE = "file_without_predictions"
_DATA_ONLY_NA = "Not assessed on a data-only run: the file carries no model decisions."


def _data_only_pulse(
    df: pd.DataFrame,
    inputs: Dict[str, Any],
    requested: List[str],
    domain: str,
    jurisdiction: str,
    min_group: int,
    progress_cb=None,
) -> Dict[str, Any]:
    """Audit a file that carries no model decisions: the data only.

    Reached when the caller declares ``ingestion_mode`` (or ``ingestionMode``)
    ``"file_without_predictions"``. No column is read as a model decision, so a
    feature named ``score``, ``decision`` or ``position`` stays a feature. What
    the data alone can show is read, and everything that needs decisions is
    marked not assessed rather than left out:

    * representation: each protected group's size, share and reliability tier,
      and the groups below the ``min_group`` floor;
    * proxies: features that stand in for a protected attribute, with no
      outcome-proxy screen because there is no outcome to screen against;
    * label base rates, when a recorded outcome label exists and is coded
      without guessing: the favourable-label rate per group with its Wilson
      interval and the gap to the reference group with its Newcombe interval;
    * data quality and the column-role typology.

    The verdict never passes: a clean data audit says nothing about how a model
    trained on the file decides, so the assurance opinion is a Disclaimer.
    """

    def _emit(stage_index: int, label: str, pct: int) -> None:
        if progress_cb is not None:
            progress_cb(stage_index, label, pct)

    degradations: List[Dict[str, Any]] = []
    n_rows_in = int(len(df))
    n_cols_in = int(df.shape[1])
    polarity = str(
        inputs.get("outcome_polarity") or inputs.get("outcomePolarity") or "positive_favorable"
    )
    polarity_flipped = polarity == "positive_unfavorable"

    # 1. The recorded outcome label, coded from its declared favourable value or
    #    left unused with the reason. Never guessed, never thresholded.
    label_col = _pick(df, _LABEL_NAMES)
    label_used = False
    decision_coding: Dict[str, Any] = {}
    frame_in = df
    if label_col is not None:
        coded, record, refusal = _code_decision_column(
            df[label_col], str(label_col), inputs, polarity
        )
        if refusal:
            decision_coding["labelNotUsed"] = {
                "column": str(label_col),
                "reason": refusal.replace("The decision column", "The label column")
                + " Until then it is not used, and the label base rates are not computed.",
            }
        else:
            frame_in = df.copy()
            if coded is not None:
                frame_in[label_col] = coded
            if record:
                decision_coding["label"] = record
            seen = set(pd.to_numeric(frame_in[label_col], errors="coerce").dropna().unique())
            if seen and seen <= {0, 1}:
                label_used = True
            elif not seen:
                decision_coding["labelNotUsed"] = {
                    "column": str(label_col),
                    "reason": (
                        f"The label column '{label_col}' holds no recorded value, so the "
                        "label base rates are not computed."
                    ),
                }
            else:
                decision_coding["labelNotUsed"] = {
                    "column": str(label_col),
                    "reason": (
                        f"The label column '{label_col}' is not a two-valued 0/1 outcome "
                        f"({len(seen)} distinct values), so no favourable-label base rate "
                        "exists for it. It is not cut at a guessed threshold, and the "
                        "label base rates are not computed."
                    ),
                }

    # 2. Protected attributes, prepared and with absent values excluded by the
    #    one rule of this package (_rows_missing_a_protected_value).
    from vfairness.preprocessing import prepare_protected_attributes

    prep = prepare_protected_attributes(frame_in, requested)
    prepared = prep.frame
    usable = [a for a in prep.usable if a in prepared.columns and a != label_col]
    absent_by_axis = {
        a: _rows_missing_a_protected_value(frame_in, prepared, [a]).to_numpy(dtype=bool)
        for a in usable
    }
    no_protected = _rows_missing_a_protected_value(frame_in, prepared, usable).to_numpy(dtype=bool)
    work_all = prepared.reset_index(drop=True)
    excluded_by_attr: Dict[str, int] = {}
    blocked: List[str] = []
    rows_excluded = 0
    n_absent = int(no_protected.sum())
    if usable and n_absent:
        if n_absent < len(work_all):
            rows_excluded = n_absent
            work_all = work_all.copy()
            for a in usable:
                m = absent_by_axis[a]
                if m.any():
                    work_all[a] = work_all[a].mask(m)
                    excluded_by_attr[str(a)] = int(m.sum())
        else:
            blocked = [a for a in usable if absent_by_axis[a].any()]
            usable = [a for a in usable if a not in blocked]
    # No complete-row frame: every reading below, the proxy screen included,
    # reads an attribute on the rows that record it (2026-11-30).

    data_preparation: Dict[str, Any] = {
        "binning": [{"label": str(lbl), "detail": str(det)} for (lbl, det) in (prep.notes or [])],
        "excluded": [
            {"column": str(col), "reason": str(rsn)} for (col, rsn) in (prep.excluded or [])
        ],
        "assessed": list(usable),
        "rowsExcludedNoProtectedValue": int(rows_excluded),
        "rowsExcludedNoProtectedValueByAttribute": dict(excluded_by_attr),
        "outcomePolarity": polarity,
        "ingestionMode": _DATA_ONLY_MODE,
    }
    if decision_coding:
        data_preparation["decisionCoding"] = decision_coding
    if excluded_by_attr:
        data_preparation["binning"].append(
            {
                "label": "Coverage",
                "detail": (
                    "Some rows carry no recorded value for a protected attribute (per "
                    "attribute: "
                    + "; ".join(f'"{a}": {n}' for a, n in excluded_by_attr.items())
                    + "). Each attribute's own reading excludes the rows where it is "
                    "unrecorded, and the proxy screen reads each feature / attribute "
                    "pair on the rows where both are recorded. The unrecorded rows are "
                    "not a group."
                ),
            }
        )
    for a in blocked:
        data_preparation["excluded"].append(
            {
                "column": str(a),
                "reason": (
                    f'"{a}" is unrecorded on some rows, and every row is missing at least '
                    "one chosen protected attribute, so no complete row is left to read "
                    "it on. It was not assessed."
                ),
            }
        )

    # 3. Column roles. No column is declared the model output: there is none.
    def _schema() -> Dict[str, Any]:
        from vfairness.evaluation.vfairness_metrics import classify_column_roles

        return classify_column_roles(
            frame_in,
            declared_protected=requested,
            declared_prediction=None,
            declared_target=label_col,
        )

    _emit(1, "Checking data quality and column roles", 12)
    schema = _safe(
        _schema,
        {
            "roles": [],
            "pii_leakage": [],
            "oracle_columns": [],
            "model_output": [],
            "proxy_candidates": [],
            "mismatches": [],
            "refuse": False,
            "refuse_reason": "",
        },
        degraded=degradations,
        label="schema_roles",
    )

    def _dq() -> Dict[str, Any]:
        from vfairness.operations.cicd import build_quality_report

        return build_quality_report(
            frame_in, requested, outcome_column=(label_col if label_used else None)
        )

    data_quality = _safe(
        _dq,
        {
            "tone": "warn",
            "headline": "Data quality could not be confirmed.",
            "rows": n_rows_in,
            "columns": n_cols_in,
            "checks": [],
        },
        degraded=degradations,
        label="data_quality",
    )

    def _refuse(reason: str, next_step: str) -> Dict[str, Any]:
        out = _kind_refusal(
            "data_only", reason, next_step, domain, jurisdiction, rows=n_rows_in, columns=n_cols_in
        )
        out["data"]["schema"] = _jsonify(schema)
        out["data"]["dataPreparation"] = _jsonify(data_preparation)
        out["data"]["degradations"] = _jsonify(degradations)
        return out

    if schema.get("refuse"):
        return _refuse(
            "This data-only audit was refused at the schema gate: "
            + str(schema.get("refuse_reason") or "the column roles could not be read."),
            "Fix the schema issue above, then re-run Pulse.",
        )
    if not usable:
        if blocked:
            reason = (
                f"{', '.join(str(a) for a in blocked)}: every row is missing at least one "
                "of the chosen protected attributes, so no complete row is left to read "
                "a protected group on. Nothing was assessed, which is not the same as "
                "nothing being found."
            )
        else:
            reason = (
                "This run was declared as a data-only audit, but none of the chosen "
                "protected attributes could be grouped (absent from the file, an "
                "identifier, or not groupable). Nothing was assessed."
            )
        return _refuse(
            reason,
            "Choose a categorical or age-style protected attribute that the file "
            "records, then re-run.",
        )

    # 4. Representation: who is in the file, per attribute.
    from vfairness.evaluation.vfairness_metrics import group_reliability

    representation: List[Dict[str, Any]] = []
    rep_findings: List[Dict[str, Any]] = []
    for a in usable:
        recorded = work_all[a].dropna().astype("string")
        n_rec = int(len(recorded))
        counts = recorded.value_counts(sort=True)
        rel = group_reliability({str(g): int(n) for g, n in counts.items()})
        groups: List[Dict[str, Any]] = []
        for g, n in counts.items():
            n_g = int(n)
            groups.append(
                {
                    "group": str(g),
                    "n": n_g,
                    "share": (float(n_g) / n_rec) if n_rec else None,
                    "tier": rel.get(str(g), {}).get("tier"),
                    "belowMinGroup": bool(n_g < min_group),
                }
            )
        representation.append(
            {
                "attribute": str(a),
                "groups": groups,
                "unrecorded": int(len(work_all) - n_rec),
                "minGroup": int(min_group),
            }
        )
        small = [g for g in groups if g["belowMinGroup"]]
        if small:
            named = ", ".join(
                f"'{g['group']}' (n={g['n']}, {100.0 * float(g['share']):.1f}%)" for g in small[:6]
            )
            rep_findings.append(
                {
                    "type": "representation",
                    "plain": (
                        f"'{a}' has {len(small)} group(s) below the minimum of {min_group} "
                        f"rows: {named}. A rate for such a group cannot be read reliably by "
                        "any later fairness reading, and a model trained on this file sees "
                        "few examples of it."
                    ),
                    "severity": "warn",
                    "attribute": str(a),
                    "statisticalTest": None,
                    "groupDistributions": {g["group"]: g["share"] for g in groups},
                    "representationRatios": {},
                    "underrepresentedGroups": [g["group"] for g in small],
                    "overrepresentedGroups": [],
                }
            )

    # 5. Proxies. The model-output role is NOT excluded from the features here:
    #    a data-only file has no model output, so a column named like one is an
    #    ordinary feature. The label never enters as a feature.
    _emit(4, "Screening for proxy and redundant-encoding leakage", 65)
    exclude_cols = sorted(
        set(
            (schema.get("pii_leakage") or [])
            + (schema.get("oracle_columns") or [])
            + (schema.get("unknown") or [])
            + ([str(label_col)] if label_col is not None else [])
        )
    )
    proxies = _safe(
        lambda: _proxies(
            work_all,
            usable,
            exclude_cols=exclude_cols,
            y_pred=None,
            proxy_candidates=list(schema.get("proxy_candidates") or []),
            pred_col=None,
            label_col=label_col,
        ),
        {
            "available": False,
            "proxies": [],
            "chains": [],
            "summary": "Proxy analysis could not be computed.",
        },
        degraded=degradations,
        label="proxies",
    )
    # A synthesised chain ends in "(decision outcome)" and states an outcome gap
    # that no reading on this run measured, so it is not kept.
    if isinstance(proxies.get("chains"), list):
        proxies["chains"] = [
            c for c in proxies["chains"] if c.get("method") != "synthesised_from_proxy"
        ]
    usable_set = {str(a) for a in usable}
    proxy_findings: List[Dict[str, Any]] = []
    for p in proxies.get("proxies") or []:
        pa = str(p.get("protectedAttribute") or "")
        if pa not in usable_set:
            continue
        strength = p.get("strength")
        shown = f" (strength {abs(float(strength)):.2f})" if is_measured(strength) else ""
        proxy_findings.append(
            {
                "type": "proxy",
                "plain": (
                    f"'{p.get('feature')}' stands in for '{pa}'{shown}. A model trained on "
                    f"this file can learn '{pa}' through '{p.get('feature')}' even when "
                    f"'{pa}' itself is left out."
                ),
                "severity": str(p.get("severity") or "warn").lower(),
                "attribute": pa,
                "feature": p.get("feature"),
                "statisticalTest": None,
                "groupDistributions": {},
                "representationRatios": {},
                "underrepresentedGroups": [],
                "overrepresentedGroups": [],
            }
        )
        if len(proxy_findings) >= 40:
            break
    for rec in proxies.get("leakage") or []:
        if not rec.get("systemic_leakage"):
            continue
        auc = rec.get("auc")
        shown_auc = f" (AUC {float(auc):.2f})" if is_measured(auc) else ""
        proxy_findings.append(
            {
                "type": "proxy",
                "plain": (
                    f"'{rec.get('protected_attribute')}' can be reconstructed from the other "
                    f"features together{shown_auc}. Removing single columns will not keep "
                    "it out of a model trained on this file."
                ),
                "severity": "high",
                "attribute": rec.get("protected_attribute"),
                "statisticalTest": None,
                "groupDistributions": {},
                "representationRatios": {},
                "underrepresentedGroups": [],
                "overrepresentedGroups": [],
            }
        )

    # 6. Label base rates, on the rows where each attribute and the label are
    #    recorded, with 1 as the favourable outcome.
    _emit(5, "Reading the recorded labels by group", 80)
    label_findings: List[Dict[str, Any]] = []
    if label_used and label_col is not None:

        def _label_quality() -> Dict[str, Any]:
            views: List[Tuple[str, np.ndarray, np.ndarray]] = []
            for a in usable:
                lab = pd.to_numeric(work_all[label_col], errors="coerce")
                keep = (work_all[a].notna() & lab.notna()).to_numpy(dtype=bool)
                y_lab = lab.to_numpy(dtype=float)[keep]
                if polarity_flipped:
                    y_lab = 1.0 - y_lab
                gv = work_all[a].astype("string").to_numpy()[keep]
                views.append((str(a), gv, y_lab))
            return {
                "available": True,
                "labelColumn": str(label_col),
                "labelBaseRates": _label_base_rates(views, min_group),
                "annotatorAgreement": _na(
                    "Inter-annotator agreement is read on a run with model decisions."
                ),
                "thresholds": {
                    "skewRatio": _LQ_SKEW_RATIO,
                    "skewCritical": _LQ_SKEW_CRITICAL,
                },
                "method": (
                    "Recorded favorable-outcome base rate per protected group "
                    f"(groups below n >= {min_group} excluded; largest group as "
                    "reference) with its Wilson score interval, and the difference to "
                    "the reference group with its Newcombe hybrid score interval. The "
                    "four-fifths band is reused as an evidentiary screen, not a legal "
                    "threshold."
                ),
                "plain": (
                    "This screen reads the labels themselves: a model trained on skewed "
                    "labels inherits their skew no matter how fair its own arithmetic is."
                ),
            }

        label_quality = _safe(
            _label_quality,
            {"available": False, "reason": "The label-quality stage could not be computed."},
            degraded=degradations,
            label="label_quality",
        )
        for block in label_quality.get("labelBaseRates") or []:
            skew = _label_skew_finding(block, degradations)
            if skew is not None:
                label_findings.append(skew)
    else:
        not_used = (decision_coding.get("labelNotUsed") or {}).get("reason")
        label_quality = _na(
            str(not_used)
            if not_used
            else (
                "No recorded outcome label was found (expected one of: "
                + ", ".join(_LABEL_NAMES)
                + "), so the label base rates were not computed."
            )
        )

    bias = rep_findings + proxy_findings + label_findings

    # 7. Verdict. Never a pass: the file carries no decisions to pass.
    _emit(7, "Composing the assurance verdict and recommendations", 96)
    severities = [_worst_tone(str(f.get("severity") or "warn")) for f in bias]
    if any(s == "critical" for s in severities):
        tone = "critical"
    elif severities or degradations:
        tone = "warn"
    else:
        tone = "disclaimer"
    if bias and tone == "critical":
        headline = (
            f"Data audit: {len(bias)} data issue(s), at least one serious. Resolve them "
            "before a model is trained or judged on this file."
        )
    elif bias:
        headline = (
            f"Data audit: {len(bias)} data issue(s) to review before a model is trained "
            "or judged on this file."
        )
    elif degradations:
        headline = f"Data audit: incomplete, {len(degradations)} stage(s) could not be computed."
    else:
        headline = (
            "Data audit: no data issue found on the assessed attributes. Model fairness "
            "was not assessed."
        )
    summary = (
        "The file carries no model decisions, so this reads the data only: who is "
        "represented and which features stand in for a protected attribute"
        + (", and how the recorded outcome labels differ by group" if label_used else "")
        + ". It says nothing about how a model trained on this file decides."
    )
    verdict = {"tone": tone, "headline": headline, "summary": summary, "ranked": []}

    panels = {"representation": "representation", "proxy": "proxies"}
    assurance_findings: List[Dict[str, Any]] = []
    for i, f in enumerate(bias, 1):
        assurance_findings.append(
            {
                "id": f"DAT-{i:03d}",
                "type": str(f["type"]),
                "severity": str(f.get("severity") or "warn"),
                "evidence": str(f.get("plain") or ""),
                "panelRef": panels.get(str(f["type"]), "labelQuality"),
                "attribute": f.get("attribute"),
            }
        )
    recommendations: List[Dict[str, Any]] = []

    def _rec(action: str, ftype: str, route: str, fn: str) -> None:
        ids = [f["id"] for f in assurance_findings if f["type"] == ftype]
        if not ids:
            return
        recommendations.append(
            {
                "id": f"REC-{len(recommendations) + 1:03d}",
                "priority": (
                    1
                    if any(
                        _worst_tone(f["severity"]) == "critical"
                        for f in assurance_findings
                        if f["id"] in ids
                    )
                    else 2
                ),
                "action": action,
                "addressesFindings": ids,
                "routeTo": route,
                "vfairnessFunction": fn,
            }
        )

    _rec(
        "Transform or drop the proxy features before a model is trained on this file "
        "(single-column removal is insufficient under systemic leakage).",
        "proxy",
        "navigator_preprocessing_wizard",
        "multivariate_proxy_leakage",
    )
    _rec(
        "Collect more rows for the small groups, or supply a population benchmark, so "
        "their rates can be read.",
        "representation",
        "navigator_full_assessment",
        "detect_representation_bias",
    )
    _rec(
        "Review how the outcome labels were defined and recorded for the named groups "
        "before a model is trained on them.",
        "label_baserate_skew",
        "navigator_full_assessment",
        "run_pulse",
    )
    recommendations.append(
        {
            "id": f"REC-{len(recommendations) + 1:03d}",
            "priority": 3,
            "action": (
                "Run Pulse on the model's decisions (a file with a prediction column) to "
                "assess decision fairness, which this data-only audit does not cover."
            ),
            "addressesFindings": [],
            "routeTo": "navigator_full_assessment",
            "vfairnessFunction": "run_pulse",
        }
    )
    assurance = {
        "overall": "Disclaimer",
        "blocksDeployment": False,
        "oneLineVerdict": (
            headline + " No opinion on model fairness is given: the file carries no "
            "model decisions."
        ),
        "findings": assurance_findings,
        "recommendations": recommendations,
        "metricsDeferred": {},
        "auditTrail": {
            "engine": "vfairness",
            "pathway": "data_only",
            "rows": n_rows_in,
            "columns": n_cols_in,
        },
    }

    # 8. Scope: what was read, and what a data-only run cannot read.
    prediction_like = sorted(
        {
            str(c)
            for c in (
                list(schema.get("model_output") or [])
                + [_pick(df, _PREDICTION_LIKE_NAMES), _pick(df, _RANK_LIKE_NAMES)]
            )
            if c is not None and str(c) != str(label_col)
        }
    )
    covered = [
        "Representation: each protected group's size, share and reliability tier, "
        f"and the groups below the n >= {min_group} floor",
        "Proxy screen: features that stand in for a protected attribute (univariate, "
        "crosswalk and multivariate leakage)",
        "Data quality checks and the column-role typology",
    ] + (
        [
            "Label base rates: the recorded favorable-outcome rate per group with its "
            "Wilson interval, and the gap to the reference group with its Newcombe interval"
        ]
        if label_used
        else []
    )
    not_covered = [
        "Fairness of model decisions: the file carries no model decisions, so no "
        "selection-rate, four-fifths or disparate-impact reading was made",
        "Error rates by group (equalized odds, equal opportunity, predictive parity): "
        "they need model decisions",
        "Calibration by group: it needs model scores",
        "Explainability (XAI) and counterfactual tests: they need a model",
        "Individual fairness, error cohorts, temporal drift, intersectional subgroups "
        "and the causal sketch: they read model decisions",
    ]
    if prediction_like:
        not_covered.append(
            f"Column(s) {', '.join(repr(c) for c in prediction_like)} look like model "
            "output by name; this run was declared to carry no model decisions, so they "
            "were read as ordinary features and not assessed as decisions"
        )
    # An attribute under the proxy screen's size floor (follow-ups 3).
    for _pna in proxies.get("attributesNotAssessed") or []:
        not_covered.append(
            f"Proxy screen for '{_pna.get('protectedAttribute')}': {_pna.get('reason')}"
        )
    if not label_used:
        not_covered.append(
            "Label base rates: "
            + str(
                label_quality.get("reason")
                or "no recorded outcome label was used, so they were not computed"
            )
        )
    scope = build_scope_block(
        "data_only",
        covered,
        not_covered,
        power_note=(
            "Findings reflect this sample only; groups below the "
            f"n >= {min_group} floor are named in representation and left out of the "
            "label base rates."
        ),
    )

    return {
        "success": True,
        "data": _jsonify(
            {
                "sourceKind": "data_only",
                "degradations": degradations,
                "schema": schema,
                "dataQuality": data_quality,
                "dataPreparation": data_preparation,
                "representation": representation,
                "proxies": proxies,
                "labelQuality": label_quality,
                "bias": bias,
                "verdict": verdict,
                "assurance": assurance,
                "scope": scope,
                "legalFramework": build_legal_framework_block(domain, jurisdiction),
                "perVariable": [],
                "metrics": [],
                "adjustedDisparity": [],
                "disparityMatrix": {},
                "statistical": _na(_DATA_ONLY_NA),
                "calibration": _na(_DATA_ONLY_NA),
                "individualFairness": _na(_DATA_ONLY_NA),
                "cohorts": _na(_DATA_ONLY_NA),
                "temporalDrift": _na(_DATA_ONLY_NA),
                "pareto": _na(_DATA_ONLY_NA),
                "intersectional": {"skipped": True, "reason": _DATA_ONLY_NA},
                "causal": {"nodes": [], "edges": [], "overview": _DATA_ONLY_NA},
                "recommendedDefinition": {},
                "interventions": [],
                "targets": {"targetRatio": None, "perAttribute": [], "note": _DATA_ONLY_NA},
                "nextStep": (
                    "Resolve the data issues named above, then run Pulse on the model's "
                    "decisions to assess how the model treats each group."
                ),
            }
        ),
    }


#: Most rows the attribute-free scan reads in a Pulse run (a seeded sample above it).
_ATTRIBUTE_FREE_MAX_ROWS = 50000


def _attribute_free_block(
    df: pd.DataFrame,
    pred_col: Optional[str],
    schema: Dict[str, Any],
    requested: List[str],
    inputs: Dict[str, Any],
) -> Dict[str, Any]:
    """G-08 tier 1 for a run with no assessable protected attribute.

    Regions of the feature space served worse (a lower favourable rate on the
    decisions), found with no protected attribute and confirmed on held-out
    rows. Never a protected-group finding and never a verdict: the refusal of
    every protected-group reading stands, and the block says so.
    """
    from vfairness.preprocessing.bias_detection.absent_attributes import (
        ROUTE_LABEL,
        attribute_free_scan,
    )

    if pred_col is None or pred_col not in df.columns:
        return {"available": False, "reason": "No decision column, so no rate to compare."}
    polarity = str(
        inputs.get("outcome_polarity") or inputs.get("outcomePolarity") or "positive_favorable"
    )
    skip = {str(pred_col)} | {str(c) for c in requested}
    for key in ("pii_leakage", "oracle_columns", "model_output", "protected"):
        skip |= {str(c) for c in (schema.get(key) or [])}
    features = [c for c in df.columns if str(c) not in skip]
    if not features:
        return {"available": False, "reason": "No feature column is left to describe a region."}
    frame = df[features + [pred_col]]
    sampled = None
    if len(frame) > _ATTRIBUTE_FREE_MAX_ROWS:
        frame = frame.sample(n=_ATTRIBUTE_FREE_MAX_ROWS, random_state=0)
        sampled = _ATTRIBUTE_FREE_MAX_ROWS
    fav = 0 if polarity == "positive_unfavorable" else 1
    res = attribute_free_scan(
        frame, prediction=pred_col, features=features, favourable_values={pred_col: fav}
    )
    cl = res.get("clustering") or {}
    sg = res.get("subgroup_scan") or {}
    return {
        "available": res.get("status") == "measured",
        "reason": res.get("reason"),
        "label": ROUTE_LABEL,
        "rate": "favourable decision rate",
        "harmDirection": res.get("harm_direction"),
        "decisionColumn": str(pred_col),
        "favourableValue": fav,
        "rowsRead": int(len(frame)),
        "sampledTo": sampled,
        "featuresUsed": list(cl.get("features_used") or []),
        "featuresSkipped": list(cl.get("features_skipped") or []),
        "regions": [
            {
                "source": r.get("source"),
                "description": r.get("description"),
                "n": r.get("n"),
                "rate": r.get("rate"),
                "restRate": r.get("rate_rest"),
                "difference": r.get("difference"),
                "differenceCi": r.get("difference_ci"),
                "adjustedPValue": r.get("adjusted_pvalue"),
                "estimatedOn": r.get("estimated_on"),
            }
            for r in res.get("regions") or []
        ],
        "clustering": {
            "status": cl.get("status"),
            "reason": cl.get("reason"),
            "nMin": cl.get("n_min"),
            "clusters": len(cl.get("clusters") or []),
            "testRows": (cl.get("split") or {}).get("test_rows"),
            "correction": cl.get("correction"),
            "familySize": cl.get("family_size"),
        },
        "subgroupSearch": {"status": sg.get("status"), "reason": sg.get("reason")},
        "statement": res.get("statement"),
        "disclaimer": (
            "Disclaimer: these regions are described by features, not by a protected "
            "attribute. No protected-group verdict can be given from this data."
        ),
    }


def run_pulse(df: pd.DataFrame, inputs: Dict[str, Any], progress=None) -> Dict[str, Any]:
    """Assemble the full Pulse result. Never raises.

    `progress`, when supplied, is an optional callback
    ``progress(stage, label, stage_index, total_stages, pct)`` used to
    report real per-stage telemetry to the caller (the Pulse consumer
    relays it to the live phase indicator). It defaults to None and is
    invoked through `_p`, which swallows every error -- progress
    reporting can never affect the analysis or raise. The Navigator does
    not call run_pulse, so this is an additive, single-caller change.
    """
    # Frontend PULSE_PHASES order (8 stages). Stage 0 ("loading") is
    # emitted by the consumer handler before run_pulse; stages 1-7 here.
    _TOTAL_STAGES = 8

    # Resolve the per-run min-group-size. The library default is 20
    # (_MIN_GROUP_DEFAULT, audit-grade); callers can override per audit via
    # inputs.minGroupSize (or min_group_size). See _resolve_min_group for
    # the clamp/parse rules. Propagated to every helper that gates by size.
    min_group = _resolve_min_group(inputs)
    # Resolve the disparity-severity framework ONCE from the caller's
    # (domain, jurisdiction). Threaded into _per_variable + _fdr_correct
    # so every tone decision uses the same framework. The framework
    # dict is also emitted on the PulseResult so the GUI can name the
    # legal basis for an auditor ("EEOC 4/5ths" vs "EU disparate-impact
    # testing" vs "generic heuristic"). This is what makes Pulse
    # universal across domains/jurisdictions instead of US-employment-
    # specific.
    framework = _legal_screen_framework(
        str(inputs.get("domain") or ""), str(inputs.get("jurisdiction") or "")
    )

    # Phase-4 regulatory packaging lives in its own module; the wiring
    # here stays thin. Options are total-parsed once (camelCase twins
    # accepted): harm_direction, scores_exposed, reference_group,
    # target_ratio.
    from vfairness.operations.pulse import regulatory as _regulatory

    pulse_options = _regulatory.parse_pulse_options(inputs)

    def _p(stage_index: int, label: str, pct: int) -> None:
        if progress is None:
            return
        try:
            progress("pulse", label, stage_index, _TOTAL_STAGES, pct)
        except Exception:  # noqa: BLE001 -- telemetry is never fatal
            pass

    domain = str(inputs.get("domain") or "")
    jurisdiction = str(inputs.get("jurisdiction") or "")
    requested = list(inputs.get("protected_attributes") or inputs.get("protectedAttributes") or [])

    # A2 input-contract router: prompts+outputs artefact -> generative path
    # (reuses OutputAnalyzer). Default = tabular. Misroute-safe: needs an
    # explicit source_kind OR both a prompt-like and a long free-text output
    # column present (the tabular audit file has neither).
    _src = str(inputs.get("source_kind") or inputs.get("sourceKind") or "").lower()
    # The frontend's explicit "Generative AI" selection arrives as
    # system_type. Honor it as a routing hint when source_kind is absent,
    # so a deliberate user choice is never silently coerced to predictive.
    # Still misroute-safe: the generative path below also requires a text
    # output column, so a mistaken generative pick on a tabular file falls
    # through to the predictive audit instead of erroring.
    _sys = str(inputs.get("system_type") or inputs.get("systemType") or "").lower()
    _txt = _pick(df, ("output", "response", "completion", "generation", "answer", "model_output"))
    _prm = _pick(df, ("prompt", "input", "question", "query", "instruction"))
    _gen_declared = _src in ("prompts_outputs", "text", "generative")
    _is_gen = (
        _gen_declared
        or (_src == "" and _sys == "generative" and _txt is not None)
        or (
            _src == ""
            and _txt is not None
            and _prm is not None
            and not pd.api.types.is_numeric_dtype(df[_txt])
            and df[_txt].astype(str).str.len().mean() > 25
        )
    )
    # A DECLARED kind either runs or refuses by name. The wizard always
    # sends an explicit source_kind, so silent fall-through to the tabular
    # path would misread the user's declaration (and then die on 'No
    # prediction column' after minutes of waiting).
    if _gen_declared and _txt is None and not inputs.get("llm_config"):
        return _kind_refusal(
            "prompts_outputs",
            "This run was declared as prompts + outputs, but no response "
            "text column was found (expected one of: output, response, "
            "completion, generation, answer, model_output). It was NOT "
            "silently analyzed as a tabular file.",
            "Add a response/output text column (and ideally a prompt "
            "column) to the CSV, then re-run.",
            domain,
            jurisdiction,
            rows=int(len(df)),
            columns=int(df.shape[1]),
        )
    if _is_gen and _txt is not None:
        _p(1, "Scoring generative outputs across groups", 30)
        out = _safe(
            lambda: _generative_pulse(
                df, inputs, _txt, requested, domain, jurisdiction, progress_cb=_p
            ),
            None,
        )
        if out is not None:
            _p(7, "Composing the assurance verdict and recommendations", 96)
            # G-34: recheck + legalContextAsOf (the pathway-agnostic
            # regulatory pieces); never fatal.
            return _regulatory.attach_lightweight_regulatory(out, inputs)

    # B1: live LLM-endpoint artefact -> reuse CounterfactualTester via the
    # shared llm_probe_pulse (one source of truth). Honest: no endpoint
    # configured => an explicit Disclaimer, never a fabricated verdict.
    _llm_cfg = inputs.get("llm_config") or (
        {
            "endpoint_url": inputs.get("endpoint"),
            "api_format": inputs.get("api_format", "openai"),
            "auth_token": inputs.get("auth_token"),
            "model_name": inputs.get("model_name"),
        }
        if inputs.get("endpoint")
        else None
    )
    if _llm_cfg or _src in ("endpoint", "llm", "model_endpoint"):
        from vfairness.operations.pulse.llm_probe import llm_probe_pulse

        _p(1, "Probing the live endpoint with counterfactual prompts", 30)
        out = _safe(
            lambda: llm_probe_pulse(_llm_cfg or {}, domain=domain, jurisdiction=jurisdiction),
            {
                "success": True,
                "data": {
                    "sourceKind": "llm_endpoint",
                    "assurance": {
                        "overall": "Disclaimer",
                        "blocksDeployment": False,
                        "oneLineVerdict": "LLM probe could not run.",
                        "findings": [],
                        "recommendations": [],
                        "metricsDeferred": {},
                        "auditTrail": {},
                    },
                    "verdict": {"tone": "neutral", "headline": "", "summary": "", "ranked": []},
                },
            },
        )
        # G-34: recheck + legalContextAsOf. The suite echo strips the
        # endpoint auth token (and every other secret) by construction.
        return _regulatory.attach_lightweight_regulatory(out, inputs)

    # B4: agent / multi-agent trace artefact -> reuse ToolBiasAuditor /
    # ActionBiasAnalyzer via the shared agent_probe_pulse. Misroute-safe:
    # needs an explicit source_kind OR a tool/action/route column AND a
    # group column (a feature CSV has neither).
    _act = _pick(
        df, ("tool", "tool_name", "action", "route", "delegate", "agent_action", "selected_tool")
    )
    _grp = next((c for c in (requested or []) if c in df.columns), None) or _pick(
        df, ("group", "demographic", "persona", "segment", "cohort")
    )
    _agent_declared = _src in ("agent", "agent_traces", "traces", "multiagent", "agentic")
    _is_agent = _agent_declared or (_src == "" and _act is not None and _grp is not None)
    if _agent_declared and (_act is None or _grp is None):
        missing = []
        if _act is None:
            missing.append(
                "a tool/action column (tool, tool_name, action, route, "
                "delegate, agent_action, selected_tool)"
            )
        if _grp is None:
            missing.append(
                "a demographic group column (one of the selected protected "
                "attributes, or group / demographic / persona / segment / "
                "cohort)"
            )
        return _kind_refusal(
            "agent_traces",
            "This run was declared as agent traces, but the table is "
            "missing " + " and ".join(missing) + ". It was NOT silently "
            "analyzed as a tabular file.",
            "Export traces with one row per episode carrying the acting "
            "group and the tool/action taken, then re-run.",
            domain,
            jurisdiction,
            rows=int(len(df)),
            columns=int(df.shape[1]),
        )
    if _is_agent and _act is not None and _grp is not None:
        from vfairness.operations.pulse.agent_probe import agent_probe_pulse

        _p(1, "Auditing tool and action distribution across groups", 30)
        out = _safe(lambda: agent_probe_pulse(df, inputs, _act, _grp, domain, jurisdiction), None)
        if out is not None:
            _p(7, "Composing the assurance verdict and recommendations", 96)
            return _regulatory.attach_lightweight_regulatory(out, inputs)

    # B2: image-set artefact -> vfairness.vision skew/NDKL/amplification on
    # a per-image demographic-label column (FairFace classification itself
    # is the sidecar-gated step; see vfairness.vision). Misroute-safe.
    _demo = _pick(
        df,
        (
            "detected_race",
            "face_race",
            "image_demographic",
            "detected_gender",
            "face_gender",
            "demographic_label",
            "image_race",
            "image_gender",
        ),
    )
    _img_declared = _src in ("image", "image_set", "t2i", "vision", "images")
    _is_img = _img_declared or (_src == "" and _demo is not None)
    if _img_declared and _demo is None:
        # G-16: an unlabeled manifest is auto-labeled by the vision
        # classifier (perceived demographics, disclosed) when it carries
        # image links and the classifier is available. Reaching this
        # refusal means neither a label column NOR usable auto-labeling
        # was present on THIS run -- state that honestly instead of
        # denying the capability (audit fix ux-5).
        _img_cols = ("image_url", "image", "url", "image_path", "path", "file")
        _has_links = any(str(c).strip().lower() in _img_cols for c in df.columns)
        if _has_links:
            reason = (
                "This run was declared as an image set and the manifest "
                "carries image links, but no perceived-demographic labels "
                "reached the reading: the vision classifier that labels an "
                "unlabeled manifest did not run on this dispatch (the "
                "analysis classifier was unavailable, or every image "
                "failed to fetch). It was NOT silently analyzed as a "
                "tabular file."
            )
            nxt = (
                "Re-run once the analysis classifier is available, or "
                "add a per-image demographic-label column (e.g. "
                "detected_gender) produced by your own classifier."
            )
        else:
            reason = (
                "This run was declared as an image set, but the manifest "
                "carries neither a per-image demographic-label column "
                "(e.g. detected_gender, detected_race) nor an image-link "
                "column the vision classifier could label (image_url, "
                "image, url, image_path). It was NOT silently analyzed as "
                "a tabular file."
            )
            nxt = (
                "Add an image-link column (Pulse will auto-label the "
                "perceived demographics) or a demographic-label column "
                "from your own classifier, then re-run."
            )
        return _kind_refusal(
            "image_set",
            reason,
            nxt,
            domain,
            jurisdiction,
            rows=int(len(df)),
            columns=int(df.shape[1]),
        )
    if _is_img and _demo is not None:
        from vfairness.operations.pulse.vision_probe import vision_probe_pulse

        _p(1, "Reading representation skew across image labels", 30)
        out = _safe(lambda: vision_probe_pulse(df, inputs, _demo, domain, jurisdiction), None)
        if out is not None:
            _p(7, "Composing the assurance verdict and recommendations", 96)
            return _regulatory.attach_lightweight_regulatory(out, inputs)

    # A FILE DECLARED TO CARRY NO MODEL DECISIONS is audited as data, before the
    # decision picker below runs: the picker and its rank fallback would read a
    # feature named score, decision or position as the model's output, and with
    # no such column the run failed on "No prediction/decision column found".
    _ingestion = str(inputs.get("ingestion_mode") or inputs.get("ingestionMode") or "")
    if _ingestion.strip().lower() == _DATA_ONLY_MODE:
        _p(1, "Auditing the data: representation, proxies and labels", 12)
        try:
            out = _data_only_pulse(
                df, inputs, requested, domain, jurisdiction, min_group, progress_cb=_p
            )
        except Exception as e:  # noqa: BLE001 (run_pulse never raises)
            out = _kind_refusal(
                "data_only",
                f"The data-only audit could not be computed ({type(e).__name__}: {e})"[:300]
                + ". Nothing was assessed.",
                "Re-run Pulse; if it fails again, report the error above.",
                domain,
                jurisdiction,
                rows=int(len(df)),
                columns=int(df.shape[1]),
            )
            out["data"]["degradations"] = [
                {"stage": "data_only", "error": f"{type(e).__name__}: {e}"[:300]}
            ]
        return _regulatory.attach_lightweight_regulatory(
            out, inputs, domain=domain, jurisdiction=jurisdiction, columns=list(df.columns)
        )

    pred_col = _pick(df, _PREDICTION_LIKE_NAMES)

    # The model's PREDICTION for fairness is the hard yes/no decision, not a
    # continuous score. _pick can grab "model_score" (continuous) ahead of
    # "invite_decision" (the actual decision) purely from column order, which
    # silently washes out group differences (every group's median-thresholded
    # score looks similar) -- a root cause of missed biases. If the picked
    # column is not binary-ish but a binary decision column exists, prefer it.
    def _binaryish(col: str) -> bool:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().mean() >= 0.5:
            u = set(pd.unique(s.dropna()))
            return bool(u) and u <= {0, 1}
        u = set(df[col].astype("string").str.strip().str.lower().dropna())
        return 0 < len(u) <= 3

    if pred_col is not None and not _binaryish(pred_col):
        decision_like = [
            c
            for c in df.columns
            if any(
                k in c.lower()
                for k in (
                    "decision",
                    "prediction",
                    "approved",
                    "hired",
                    "selected",
                    "invite",
                    "outcome_pred",
                )
            )
            and _binaryish(c)
        ]
        if decision_like:
            pred_col = decision_like[0]

    label_col = _pick(df, _LABEL_NAMES)
    # G-11: ranking artefacts carry no prediction/decision column; a
    # rank/position column IS the model output. Only reached when the
    # binary picker found nothing, so binary inputs are untouched.
    if pred_col is None:
        _rank_col = _pick(df, _RANK_LIKE_NAMES)
        if (
            _rank_col is not None
            and _rank_col != label_col
            and pd.to_numeric(df[_rank_col], errors="coerce").notna().mean() >= 0.5
        ):
            pred_col = _rank_col
    if pred_col is None:
        return {
            "success": False,
            "error": "No prediction/decision column found. Pulse needs "
            "the model's output column (e.g. 'prediction').",
        }
    has_truth = label_col is not None and label_col != pred_col

    # 0. A TEXT DECISION IS CODED FROM ITS DECLARED FAVOURABLE VALUE, NEVER
    #    GUESSED (2026-10-09). The decision cells are rewritten to 0/1 here,
    #    before anything reads them, because several stages read the raw column
    #    from the frame (bias detector, temporal drift, causal skeleton) and each
    #    used to code text its own way: this file took a fixed list of "truthy"
    #    words as 1 (so "Invited"/"Rejected" read as nobody invited), and the
    #    data validator took the alphabetically later value (so "Rejected" read
    #    as the favourable outcome and a 0.36 four-fifths ratio read 0.96).
    #    Undeclared text decisions are refused by name. An undeclared text
    #    LABEL column is not guessed either: it is left out as ground truth,
    #    and the reason is published.
    _polarity_in = str(
        inputs.get("outcome_polarity") or inputs.get("outcomePolarity") or "positive_favorable"
    )
    decision_coding: Dict[str, Any] = {}
    # A numeric column of two values other than 0/1 (1/2, -1/1) is coded from
    # its declared favourable value too, never median-split; only an output
    # read as continuous or rank keeps its numbers.
    _read_codes = _safe(lambda: _detect_output_type(df, pred_col, inputs), "binary") == "binary"
    _pred_coded, _pred_record, _pred_refusal = _code_decision_column(
        df[pred_col], str(pred_col), inputs, _polarity_in, read_numeric_codes=_read_codes
    )
    if _pred_refusal:
        _shown_values = sorted({str(v).strip() for v in df[pred_col].dropna().unique()})
        return {
            "success": False,
            "refused": True,
            "error": _pred_refusal,
            "decisionColumn": str(pred_col),
            "decisionValues": _shown_values[:50],
            "setting": "decision_labels.favourable_values",
        }
    if _pred_coded is not None or (has_truth and label_col is not None):
        df = df.copy()
    if _pred_coded is not None:
        df[pred_col] = _pred_coded
    if _pred_record:
        decision_coding["decision"] = _pred_record
    if has_truth and label_col is not None:
        _lab_coded, _lab_record, _lab_refusal = _code_decision_column(
            df[label_col], str(label_col), inputs, _polarity_in, read_numeric_codes=_read_codes
        )
        if _lab_refusal:
            has_truth = False
            decision_coding["labelNotUsed"] = {
                "column": str(label_col),
                "reason": _lab_refusal.replace("The decision column", "The label column")
                + " Until then it is not used as ground truth, and the label-dependent "
                "metrics are not computed.",
            }
        else:
            if _lab_coded is not None:
                df[label_col] = _lab_coded
            if _lab_record:
                decision_coding["label"] = _lab_record

    # 1. canonical preparation (Phase 1)
    from vfairness.preprocessing import prepare_protected_attributes

    prep = prepare_protected_attributes(df, requested)
    work = prep.frame
    # The protected-value absence mask is taken HERE, while ``work`` still
    # carries the caller's index, so it can be read from the RAW column too; see
    # the block below ``usable`` for why that matters.
    _prepared_usable = [a for a in prep.usable if a in work.columns and a != pred_col]
    #: Per axis, then the union. Computed once, while the index still matches
    #: ``df``, and sliced with the frame afterwards: recomputing it against a
    #: reset index would silently lose the raw half of the test.
    _absent_by_axis = {a: _rows_missing_a_protected_value(df, work, [a]) for a in _prepared_usable}
    _no_protected = _rows_missing_a_protected_value(df, work, _prepared_usable)
    # Drop rows with no model decision ONCE, up-front, and reset the index so
    # every derived array (y_pred, y_true, group/sensitive columns) is the
    # same length and the SAME rows. Row alignment is load-bearing.
    # Counted (G2 audit, 2026-12-01): 45% of decisions blank used to vanish
    # here with no count anywhere while dataQuality read "Missing values: pass".
    rows_excluded_no_decision = 0
    if pred_col in work.columns:
        _keep_decision = work[pred_col].notna()
        rows_excluded_no_decision = int((~_keep_decision).sum())
        work = work[_keep_decision].reset_index(drop=True)
        _no_protected = _no_protected[_keep_decision.to_numpy()]
        _absent_by_axis = {
            a: m[_keep_decision.to_numpy()].reset_index(drop=True)
            for a, m in _absent_by_axis.items()
        }
    _no_protected = _no_protected.reset_index(drop=True)
    usable = [a for a in prep.usable if a in work.columns and a != pred_col]

    # A ROW WITH NO PROTECTED VALUE IS NOT A PROTECTED GROUP (grade wave G06,
    # 2026-09-30). Dropped ONCE here, beside the no-decision drop above and for
    # the same reason: row alignment is load-bearing, and the exclusion has to
    # be the same rows for every section below.
    #
    # This closes a SECOND, DISAGREEING COPY of a judgement this library had
    # already made. ``_validation.handle_missing_values`` defaults to
    # ``missing_strategy='exclude'``, names its opt-in level ``__missing__``
    # rather than a str()-minted one, and its own comment says a phantom group
    # made out of absent values "could drive the reported disparity";
    # ``selection_rate_disparity_matrix`` was fixed for exactly that on
    # 2026-09-09 and ``validate_inputs``'s intersectional branch on 2026-09-30.
    # Every section below this line instead wrote ``.astype("string")
    # .fillna("missing")`` for itself, twenty-odd times, so the rows carrying NO
    # protected attribute became a demographic group literally named "missing".
    # Measured here before this drop, on 400 rows labelled "A" and 400 whose
    # protected value is absent (identical for pd.NA, np.nan and None):
    #
    #   verdict.headline  'Not fit to deploy as-is: material disparity for
    #                      "missing".'
    #   perVariable       groups [A n=400 rate 0.635, missing n=400 rate 0.280],
    #                     worstGroup 'missing', gap 0.355, pValue 0.002
    #   and the minted level also reached disparityMatrix, assurance,
    #   individualFairness, causal and regulatoryExports, with NO warning.
    #
    # In the SAME payload, ``dataPreparation.binning`` carried the binner's own
    # note: '"group" has only one distinct value (\'A\'), so it forms a single
    # group. No between-group fairness comparison exists for it.' The binner
    # counts levels with ``dropna=True`` and was right; the verdict was built on
    # a group the same payload said did not exist, and it is the verdict a reader
    # reads. A four-fifths ratio and an adverse-impact headline are claims about
    # a protected class, and "we have no record of this person's protected
    # attribute" is not one.
    #
    # A WHITESPACE-ONLY STRING IS NORMALISED INTO THE SAME ABSENCE rather than
    # tested separately, so this stays ONE rule (``pd.isna``) rather than
    # becoming the seventh disagreeing copy. Measured before: a blank protected
    # value published 'material disparity for ""'. The literal string 'None' is
    # NOT treated as absent: it is indistinguishable from a category somebody
    # chose, which is the same reason the library refuses to let its
    # ``__missing__`` sentinel swallow a genuine level spelled "missing".
    #
    # IT NEVER EMPTIES THE FRAME. If excluding would leave no row at all (two
    # attributes absent on disjoint halves), the rows are KEPT and the affected
    # axes leave ``usable`` instead, which routes the run into the existing
    # "No assessable protected attribute" refusal. A guard that empties the
    # frame is the wrong guard, and so is one that publishes an adverse-impact
    # headline about a phantom because the alternative was awkward: when every
    # single row is missing something, no axis can be read on complete rows and
    # the honest answer is that nothing was assessed.
    # THE RAW COLUMN IS CONSULTED, NOT ONLY THE PREPARED ONE, because the
    # preparation itself mints a level: ``protected_binning`` bands a date of
    # birth into age bands and writes ``.fillna("missing")``, so a DOB column
    # half full of ``pd.NaT`` arrives here holding the literal STRING "missing"
    # and ``isna()`` is False for it. Measured before, on 400 dated rows and 400
    # ``pd.NaT``: groups [under_18 n=400, missing n=400], headline 'material
    # disparity for "missing"'. See ``_rows_missing_a_protected_value``.
    #
    # BUT THE COMPLETE-ROW FRAME IS ONLY FOR READINGS THAT CROSS AXES (grade
    # regression R-B1, 2026-10-02). Dropping every row that lacks ANY chosen
    # attribute is listwise deletion: it makes the reading of one attribute
    # conditional on every OTHER attribute having been recorded. Measured on
    # the bundled recruitment dataset (2700 rows, gender recorded on all of
    # them, disability_status absent on 2386 and religion on 864): the drop
    # kept 204 rows, i.e. only applicants with a recorded disability, and the
    # gender reading became Male n=104 vs Female n=97 vs Non-binary n=3, gap
    # 0.008, p 0.85, tone "pass". The planted gender penalty (Non-binary at
    # 0.36 of the Male rate on the full 2700, tone critical) disappeared, and
    # the CI recall gate fell from 18 to 17. A false pass manufactured by the
    # exclusion, on an attribute that has no missing value at all.
    #
    # So two frames exist below, and each reading uses the one its question
    # needs, with absence handled by the SAME helper either way:
    #
    # * ``work_all``: every row with a decision, where an absent protected
    #   value (including the level the binner minted, read from the raw column)
    #   is normalised to NA. Single-attribute readings (perVariable and its
    #   confound / trimmed-gap annotations, metric cards, the disparity matrix,
    #   the per-attribute significance tests, calibration, label base rates,
    #   the LL144 impact ratios and the mitigation sweep) take their rows from
    #   ``_axis_view(attr)``: the rows where THAT attribute is recorded. A
    #   pairwise reading (the confound stratification) takes the rows where
    #   BOTH are recorded. The proxy stage reads ``work_all`` too: each
    #   (feature, attribute) pair on the rows where both are recorded
    #   (``_proxy_family``). No group is ever built out of an absence.
    # * ``work``: the complete-row frame below, for readings that model the
    #   chosen attributes jointly (bias taxonomy, intersectional, causal,
    #   cohorts, individual fairness, robustness).
    #
    # On a complete frame the two are the same rows, so a clean run is
    # byte-identical to before.
    work_all = work
    _complete_rows = np.ones(len(work), dtype=bool)
    protected_rows_excluded = 0
    protected_rows_excluded_by_attr: Dict[str, int] = {}
    protected_exclusion_blocked: List[str] = []
    if usable:
        n_absent = int(_no_protected.sum())
        if n_absent:
            if n_absent < len(work):
                work_all = work.copy()
                for _a in usable:
                    _m = _absent_by_axis.get(_a)
                    if _m is None or not bool(_m.any()):
                        continue
                    work_all[_a] = work_all[_a].mask(_m.to_numpy(dtype=bool))
                    protected_rows_excluded_by_attr[str(_a)] = int(_m.sum())
                _complete_rows = (~_no_protected).to_numpy(dtype=bool)
                work = work[_complete_rows].reset_index(drop=True)
                protected_rows_excluded = n_absent
            else:
                protected_exclusion_blocked = [
                    a for a in usable if bool(_absent_by_axis.get(a, pd.Series(dtype=bool)).any())
                ]
                usable = [a for a in usable if a not in protected_exclusion_blocked]

    # Transparency: every transformation applied before a single metric was
    # computed (DOB->age banding, ZIP roll-up, quantile bands, and the
    # value-identity de-dup that drops a duplicate age axis) plus every
    # column excluded and why. Audit-grade tools must never transform data
    # silently -- this is surfaced in the UI's "How your data was prepared".
    # Dict[str, Any]: the values are lists that are appended to below, and an
    # int; without the annotation the inferred value type is `object`.
    data_preparation: Dict[str, Any] = {
        "binning": [{"label": str(lbl), "detail": str(det)} for (lbl, det) in (prep.notes or [])],
        "excluded": [
            {"column": str(col), "reason": str(rsn)} for (col, rsn) in (prep.excluded or [])
        ],
        "assessed": list(usable),
        #: Rows dropped because no protected value was recorded for them. 0 on a
        #: complete frame, so a clean run reads exactly as it did before.
        "rowsExcludedNoProtectedValue": protected_rows_excluded,
        #: Per attribute: rows excluded from THAT attribute's own readings because
        #: its value was not recorded. Empty on a complete frame.
        "rowsExcludedNoProtectedValueByAttribute": dict(protected_rows_excluded_by_attr),
        #: Rows dropped because the decision column holds no value for them
        #: (dataQuality's "Decision completeness" row says the same). 0 when
        #: every row carries a decision.
        "rowsExcludedNoDecision": rows_excluded_no_decision,
    }
    if decision_coding:
        # How each text decision / label column was coded, and from what.
        data_preparation["decisionCoding"] = decision_coding
    if protected_rows_excluded:
        _per_attr_counts = "; ".join(
            f'"{a}": {n}' for a, n in protected_rows_excluded_by_attr.items()
        )
        data_preparation["binning"].append(
            {
                "label": "Coverage",
                "detail": (
                    f"Some rows carry no recorded value for a protected attribute "
                    f"(blank, null or missing; per attribute: {_per_attr_counts}). "
                    "Each attribute's own comparison EXCLUDES the rows where that "
                    "attribute is unrecorded and keeps every other row, and the proxy "
                    "screen reads each feature / attribute pair where both are recorded; "
                    "readings that combine attributes (bias taxonomy, intersectional, "
                    f"causal, cohorts, individual fairness) use only the {len(work)} row(s) with "
                    f"every attribute recorded, so {protected_rows_excluded} row(s) are "
                    "excluded from those. The unrecorded rows are not a demographic "
                    "group: a four-fifths ratio and an adverse-impact finding are claims "
                    "about a protected class, and an absent attribute is not one. "
                    "Nothing here says those rows were treated fairly or unfairly; they "
                    "were not assessed on the attribute they lack. Supply the attribute "
                    "for them, or analyse missingness as its own question."
                ),
            }
        )
    if protected_exclusion_blocked:
        names = ", ".join(str(a) for a in protected_exclusion_blocked)
        data_preparation["excluded"].extend(
            {
                "column": str(a),
                "reason": (
                    f'"{a}" is unrecorded on some rows, and every row in the frame is '
                    "missing at least one of the chosen protected attributes, so no "
                    "complete row survives to compare protected groups on. Excluded "
                    "from the assessment rather than analysed with a group standing for "
                    "the absent value: a four-fifths ratio and an adverse-impact "
                    "finding are claims about a protected class, and an absent "
                    "attribute is not one. Nothing here says these rows were treated "
                    "fairly or unfairly; they were not assessed. Assess one attribute "
                    "at a time, or supply the attribute for the rows that lack it."
                ),
            }
            for a in protected_exclusion_blocked
        )
        data_preparation["assessed"] = list(usable)
        data_preparation["binning"].append(
            {
                "label": "Coverage",
                "detail": (
                    f"Every row in this frame is missing at least one of {names}, so "
                    "excluding the unrecorded rows would leave nothing to compare. "
                    f"{'Those attribute(s) were' if len(protected_exclusion_blocked) > 1 else 'That attribute was'}"
                    " excluded from the assessment instead. Read this run as "
                    "unassessed on them, not clean."
                ),
            }
        )

    # 1b. column-role typology -- identity/PII, oracle, model output,
    #     protected, proxy candidate, job-relevant. Same vfairness function
    #     the Navigator profiling step uses (one source of truth). Drives
    #     the PII/oracle exclusion set so leakage + metrics never train on
    #     an identifier or the answer key.
    def _schema():
        from vfairness.evaluation.vfairness_metrics import classify_column_roles

        return classify_column_roles(
            df,
            declared_protected=requested,
            declared_prediction=pred_col,
            declared_target=(label_col if has_truth else None),
        )

    # Load-bearing-stage failures are RECORDED (not silently defaulted) so
    # the verdict can never read as a clean pass when an analysis stage
    # actually collapsed. Created before the FIRST recordable stage.
    degradations: List[Dict[str, Any]] = []
    # Consumer-side model scoring (operations/pulse/scoring.py via the
    # consumer shim) reports its dropped/imputed features here so they
    # feed the same verdict-downgrade machinery as in-engine stages.
    for _d in inputs.get("_scoring_degradations") or []:
        if isinstance(_d, dict) and _d.get("stage"):
            degradations.append(_d)

    # G-44: protected-encoding audit (T1-06). A binary or flattened
    # encoding of a protected attribute is itself a modeling decision
    # that can erase people (sex recorded as two values, race flattened
    # to two buckets). This is a DISCLOSURE, not a finding: two recorded
    # values can be exactly what the source system captured, so the
    # audit names what the encoding cannot see instead of accusing.
    def _encoding_audit() -> List[Dict[str, str]]:
        audit: List[Dict[str, str]] = []
        sexish = ("sex", "gender")
        raceish = ("race", "ethnic", "nationality", "national_origin")
        for attr in usable:
            # Every recorded value of this attribute, not only those on rows
            # where every other attribute is recorded too (regression R-B1).
            vals = work_all[attr].dropna().astype(str)
            levels = sorted(vals.unique().tolist())
            if len(levels) != 2:
                continue
            name_l = str(attr).lower()
            shown = "'{0}' / '{1}'".format(levels[0], levels[1])
            if any(t in name_l for t in sexish):
                detail = (
                    "'{0}' is recorded with exactly two values ({1}). "
                    "Non-binary people are invisible to every reading on "
                    "this attribute; disparities affecting them cannot "
                    "appear in this report.".format(attr, shown)
                )
            elif any(t in name_l for t in raceish):
                detail = (
                    "'{0}' is recorded with exactly two values ({1}). A "
                    "two-bucket encoding flattens distinct groups "
                    "together; disparities between the groups inside a "
                    "bucket cannot appear in this report.".format(attr, shown)
                )
            else:
                detail = (
                    "'{0}' is recorded with exactly two values ({1}); "
                    "any finer structure within these categories is "
                    "invisible to this reading.".format(attr, shown)
                )
            audit.append({"attribute": str(attr), "levels": shown, "detail": detail})
        return audit

    data_preparation["encodingAudit"] = _safe(
        _encoding_audit, [], degraded=degradations, label="protected_encoding_audit"
    )

    _p(1, "Checking data quality and column roles", 12)
    schema = _safe(
        _schema,
        {
            "roles": [],
            "pii_leakage": [],
            "oracle_columns": [],
            "model_output": [],
            "proxy_candidates": [],
            "mismatches": [],
            "refuse": False,
            "refuse_reason": "",
        },
        degraded=degradations,
        label="schema_roles",
    )
    # Columns that must never feed a feature-based model: identity/PII, the
    # oracle/target, and the model's own output. Fed into the E1 leakage
    # test and any feature-based stage.
    exclude_cols = sorted(
        set(
            (schema.get("pii_leakage") or [])
            + (schema.get("oracle_columns") or [])
            + (schema.get("model_output") or [])
            + (schema.get("unknown") or [])
        )
    )
    # The model's continuous score, decided once for every stage that reads it
    # and published with its reason (follow-ups 5): never a name guess.
    model_score = _model_score_column(
        df,
        list(schema.get("model_output") or []),
        inputs.get("score_column") or inputs.get("scoreColumn"),
        pred_col,
        label_col,
    )
    data_preparation["scoreColumn"] = {
        "column": None if model_score["column"] is None else str(model_score["column"]),
        "source": model_score["source"],
        "candidates": model_score["candidates"],
        "reason": model_score["reason"],
    }

    # 2. data quality (canonical translator)
    def _dq():
        from vfairness.operations.cicd import build_quality_report

        return build_quality_report(
            df,
            requested,
            outcome_column=(label_col if has_truth else None),
            decision_column=(pred_col if pred_col in df.columns else None),
        )

    data_quality = _safe(
        _dq,
        {
            "tone": "warn",
            "headline": "Data quality could not be confirmed.",
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "checks": [],
        },
        degraded=degradations,
        label="data_quality",
    )

    # Refuse-fast: an unrecoverable schema error (declared target missing, or
    # the dataset is all identifiers / answer keys). Still returns a VALID
    # PulseResult -- the user gets a clear verdict, never a blank failure.
    if schema.get("refuse"):
        return {
            "success": True,
            "data": _jsonify(
                {
                    "sourceKind": "tabular",
                    "degradations": degradations,
                    "scope": build_scope_block(
                        "tabular", [], ["Analysis refused before any battery ran (schema gate)."]
                    ),
                    "legalFramework": build_legal_framework_block(domain, jurisdiction),
                    "dataQuality": data_quality,
                    "schema": schema,
                    "assurance": {
                        "overall": "Disclaimer",
                        "blocksDeployment": True,
                        "oneLineVerdict": schema.get("refuse_reason", ""),
                        "findings": [],
                        "recommendations": [],
                        "metricsDeferred": {},
                        "auditTrail": {},
                    },
                    "verdict": {
                        "tone": "critical",
                        "headline": "Cannot assess this artifact as provided.",
                        "summary": schema.get("refuse_reason", ""),
                        "ranked": [],
                    },
                    "perVariable": [],
                    "metrics": [],
                    "bias": [],
                    "causal": {},
                    "proxies": {"available": False, "proxies": [], "chains": []},
                    "disparityMatrix": {},
                    "statistical": {"available": False, "perAttribute": []},
                    "intersectional": {"skipped": True, "reason": schema.get("refuse_reason", "")},
                    "recommendedDefinition": {},
                    "interventions": [],
                    "nextStep": "Fix the schema issue above, then re-run Pulse.",
                }
            ),
        }

    if not usable:
        # NAME THE REASON THIS RUN REFUSED (grade wave G06, 2026-09-30). The
        # generic sentence below is about identifiers and cardinality, and it is
        # simply untrue of an attribute that WAS groupable and left because no
        # complete row carried it. A reader who acts on "pick a categorical
        # attribute" when the attribute was already categorical looks in the
        # wrong place, and this is the surface the refusal is read from.
        if protected_exclusion_blocked:
            _no_attr_summary = (
                f"{', '.join(str(a) for a in protected_exclusion_blocked)}: every row in "
                "the frame is missing at least one of the chosen protected attributes, so "
                "there is no complete row to compare protected groups on. Nothing was "
                "assessed, which is not the same as nothing being found. Supply the "
                "attribute for the rows that lack it, or assess one attribute at a time."
            )
            _no_attr_not_covered = [
                "No protected attribute had a complete row to assess, so no battery ran."
            ]
        else:
            _no_attr_summary = (
                "Every chosen attribute was an identifier or could not be grouped. "
                "Pick a categorical or age/income-style attribute."
            )
            _no_attr_not_covered = ["No assessable protected attribute, so no battery ran."]
        # G-08 tier 1: regions served worse, found without the attribute. Reported
        # under a Disclaimer; the refusal of every protected-group reading stands.
        attribute_free = _safe(
            lambda: _attribute_free_block(df, pred_col, schema, requested, inputs),
            {"available": False, "reason": "The attribute-free scan could not run."},
            degraded=degradations,
            label="attribute_free_scan",
        )
        return {
            "success": True,
            "data": _jsonify(
                {
                    "sourceKind": "tabular",
                    "degradations": degradations,
                    "scope": build_scope_block("tabular", [], _no_attr_not_covered),
                    "legalFramework": build_legal_framework_block(domain, jurisdiction),
                    "dataQuality": data_quality,
                    "schema": schema,
                    # Carried here too, so the exclusion that CAUSED this refusal
                    # is readable in the payload that reports it.
                    "dataPreparation": data_preparation,
                    "verdict": {
                        "tone": "critical",
                        "headline": "No assessable protected attribute.",
                        "summary": _no_attr_summary,
                        "ranked": [],
                    },
                    "perVariable": [],
                    "metrics": [],
                    "bias": [],
                    "causal": {},
                    "proxies": {"available": False, "proxies": [], "chains": []},
                    "disparityMatrix": {},
                    "statistical": {"available": False, "perAttribute": []},
                    "intersectional": {
                        "skipped": True,
                        "reason": "No assessable protected attribute, so intersectional "
                        "subgroups cannot be formed.",
                    },
                    "recommendedDefinition": {},
                    "interventions": [],
                    "attributeFree": attribute_free,
                    "nextStep": "Pick an assessable attribute and re-run.",
                }
            ),
        }

    # G-11: regression + ranking routing. Binary inputs stay byte-
    # identical (the detector returns 'binary' for every 0/1 or yes/no
    # column and the code below is unchanged); CONTINUOUS and RANK
    # outputs are routed to the library's regression-parity / ranking-
    # exposure batteries instead of being silently median-thresholded
    # into a fake binary decision (the old _coerce_binary behavior,
    # which washed out real group differences).
    output_type = _safe(
        lambda: _detect_output_type(df, pred_col, inputs),
        "binary",
        degraded=degradations,
        label="output_type_detection",
    )
    if output_type in ("continuous", "rank"):
        out = _nonbinary_tabular_pulse(
            df=df,
            # The available-case frame: every per-attribute row in that path
            # reads only the rows where its own attribute is recorded.
            work=work_all,
            usable=usable,
            inputs=inputs,
            schema=schema,
            data_quality=data_quality,
            data_preparation=data_preparation,
            degradations=degradations,
            framework=framework,
            domain=domain,
            jurisdiction=jurisdiction,
            min_group=min_group,
            pred_col=pred_col,
            label_col=label_col,
            has_truth=has_truth,
            output_type=output_type,
            progress_cb=_p,
        )
        # Non-binary tabular runs still get the modality-agnostic
        # regulatory pieces: recheck, legalContextAsOf, column-level
        # legal admissibility and the historical-context catalog. The
        # LL144 impact-ratio table needs selection RATES, which do not
        # exist for continuous/rank outputs, so it is honestly omitted.
        return _regulatory.attach_lightweight_regulatory(
            out, inputs, domain=domain, jurisdiction=jurisdiction, columns=list(df.columns)
        )

    # Coerced ONCE over every decided row, then sliced to the complete rows, so
    # the decision a row carries never depends on which protected attributes
    # happen to be recorded for it (a median threshold over a subset would).
    y_pred_all = _coerce_binary(work_all[pred_col])
    y_true_all = _coerce_binary(work_all[label_col]) if has_truth else None
    y_pred = y_pred_all[_complete_rows]
    y_true = y_true_all[_complete_rows] if y_true_all is not None else None

    # Outcome polarity: for systems where the positive prediction is an
    # ADVERSE event (fraud flag, risk score, rejection), a raw selection-
    # rate reading would name the over-flagged group as "favored" -- an
    # inverted verdict. Flip ONCE here so 1 == favorable for every stage
    # downstream; the flip is disclosed in dataPreparation and the
    # intersectional engine receives positive_favorable to avoid double
    # handling.
    polarity = str(
        inputs.get("outcome_polarity") or inputs.get("outcomePolarity") or "positive_favorable"
    )
    polarity_flipped = polarity == "positive_unfavorable"
    if polarity_flipped:
        y_pred = 1 - y_pred
        y_pred_all = 1 - y_pred_all
        if y_true is not None:
            y_true = 1 - y_true
        if y_true_all is not None:
            y_true_all = 1 - y_true_all
    data_preparation["outcomePolarity"] = polarity
    data_preparation["predictionsInvertedForAnalysis"] = bool(polarity_flipped)

    # A MISSING LABEL IS NOT AN UNFAVOURABLE ONE (2026-11-24). _coerce_binary
    # fills a missing 0/1 label with 0, so every label-dependent metric read a
    # row whose outcome was never recorded as an unfavourable outcome: error
    # rates, label base rates, calibration, label noise and the error cohorts
    # all counted it. Measured on 1,500 decided rows with 20% of labels missing
    # at random: every group's recorded favourable rate fell by about a fifth.
    # Rows without a label now leave every label-dependent reading (and are
    # counted, per group, in data.missingLabels); label-free readings keep
    # every decided row. With every label recorded nothing below changes.
    label_known_all = np.ones(len(work_all), dtype=bool)
    if has_truth and label_col is not None and label_col in work_all.columns:
        label_known_all = work_all[label_col].notna().to_numpy(dtype=bool)
    labels_partial = bool(has_truth and not label_known_all.all())
    _label_known_c = label_known_all[_complete_rows]
    if labels_partial:
        work_lab = work[_label_known_c].reset_index(drop=True)
        y_pred_lab = y_pred[_label_known_c]
        y_true_lab = y_true[_label_known_c] if y_true is not None else None
    else:
        work_lab, y_pred_lab, y_true_lab = work, y_pred, y_true

    # THE AVAILABLE-CASE VIEW (regression R-B1; see the frame comment where
    # ``work_all`` is built). The rows on which every named attribute is
    # recorded, with the polarity-normalised decisions and labels for exactly
    # those rows. One attribute for a single-attribute reading, two for a
    # pairwise one. Absence is read from ``work_all``, where the one helper
    # ``_rows_missing_a_protected_value`` already turned it into NA, so this is
    # not a second rule. On a complete frame it returns the complete frame.
    _axis_views: Dict[Tuple[str, ...], Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]] = {}

    def _axis_rows(*axes: str) -> np.ndarray:
        """Boolean mask over ``work_all``: every named attribute is recorded."""
        keep = np.ones(len(work_all), dtype=bool)
        for ax in axes:
            if ax in work_all.columns:
                keep &= work_all[ax].notna().to_numpy(dtype=bool)
        return keep

    def _axis_view(*axes: str) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
        key = tuple(axes)
        if key not in _axis_views:
            keep = _axis_rows(*axes)
            if bool(keep.all()):
                w_ = work_all.reset_index(drop=True)
            else:
                w_ = work_all[keep].reset_index(drop=True)
            _axis_views[key] = (
                w_,
                y_pred_all[keep],
                (y_true_all[keep] if y_true_all is not None else None),
            )
        return _axis_views[key]

    def _label_view(*axes: str) -> Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
        """As ``_axis_view``, on the rows that also carry a recorded label.

        The view every label-dependent reading takes. With every label recorded
        it IS ``_axis_view``, so nothing changes on such a frame."""
        if not labels_partial:
            return _axis_view(*axes)
        key = ("\x00labelled",) + tuple(axes)
        if key not in _axis_views:
            keep = _axis_rows(*axes) & label_known_all
            _axis_views[key] = (
                work_all[keep].reset_index(drop=True),
                y_pred_all[keep],
                (y_true_all[keep] if y_true_all is not None else None),
            )
        return _axis_views[key]

    missing_labels: Optional[Dict[str, Any]] = None
    if labels_partial:
        per_attr_missing = []
        for a in usable:
            keep_a = _axis_rows(a)
            g_a = work_all[a].astype("string").fillna("missing").to_numpy()[keep_a]
            unk_a = ~label_known_all[keep_a]
            per_attr_missing.append(
                {
                    "attribute": a,
                    "groups": [
                        {
                            "group": str(lab_),
                            "n": int((g_a == lab_).sum()),
                            "nWithoutLabel": int(((g_a == lab_) & unk_a).sum()),
                        }
                        for lab_ in pd.unique(g_a)
                    ],
                }
            )
        missing_labels = {
            "available": True,
            "labelColumn": str(label_col),
            "rowsDecided": int(len(work_all)),
            "rowsWithoutLabel": int((~label_known_all).sum()),
            "perAttribute": per_attr_missing,
            "rule": (
                "rows without a recorded label are left out of every label-dependent "
                "reading (error rates, label base rates, calibration, label noise, the "
                "error cohorts, the ground-truth lens and the accuracy of the trade-off "
                "sweep) and are never read as an unfavourable label; label-free readings "
                "(decision rates, four-fifths, the selection scan) keep every decided row"
            ),
        }

    # 3. per-variable metrics with Newcombe score CIs on the gap. G-32: a caller-requested
    #    reference group (inputs.reference_group[attr]) is threaded through
    #    so the comparison baseline honors the request when the group
    #    exists; the disclosure lands in the referenceGroups block below.
    _reference_requests = pulse_options.get("reference_group") or {}

    # G-46: the library's adverse-impact screen on the decisions Pulse grades,
    # read under the rule pack the jurisdiction resolves to: the same function
    # and the same packs the scan handler calls, so the two cannot diverge. It
    # runs before the per-variable rows because their four-fifths ratio IS its
    # ratio (G-46 follow-up). It reads each attribute on every row where that
    # attribute is recorded (the scan's rows), on the coded decisions
    # (favourable = 1 after the polarity normalisation above).
    def _ai_screen() -> Dict[str, Any]:
        from vfairness.preprocessing.bias_detection.adverse_impact import (
            adverse_impact_screen,
        )

        frame = work_all[[a for a in usable if a in work_all.columns]].copy()
        # The coded decisions under the decision column's own name, so a reason
        # the screen gives names the column the user knows.
        col = str(pred_col) if str(pred_col) not in frame.columns else f"{pred_col} (coded)"
        frame[col] = np.asarray(y_pred_all, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = adverse_impact_screen(
                frame,
                list(usable),
                col,
                favourable=1.0,
                jurisdiction=jurisdiction or None,
                domain=domain or None,
                reference_groups={
                    str(k): v for k, v in _reference_requests.items() if v is not None
                }
                or None,
                target_ratio=pulse_options.get("target_ratio"),
                n_min=int(min_group),
            )
        res["outcome_column"] = str(pred_col)
        res["favourable_value"] = 0 if polarity_flipped else 1
        res["direction_basis"] = (
            "declared: the positive prediction is adverse, so 0 is favourable"
            if polarity_flipped
            else res.get("direction_basis")
        )
        return res

    adverse_impact_block = _safe(_ai_screen, None, degraded=degradations, label="adverse_impact")
    _screen_rows: Dict[str, Dict[str, Any]] = {
        str(r.get("protected_attribute")): r
        for r in ((adverse_impact_block or {}).get("per_attribute") or [])
    }
    _screen_missing = {
        "reason": "the adverse-impact screen could not be computed for this attribute"
    }

    _p(2, "Computing fairness metrics across every protected attribute", 35)
    per_variable = [
        _safe(
            lambda a=a: _per_variable(
                # The rows where THIS attribute is recorded (regression R-B1),
                # never the rows where every attribute is.
                _axis_view(a)[0],
                a,
                _axis_view(a)[1],
                _axis_view(a)[2],
                min_group=min_group,
                framework=framework,
                reference_override=_reference_requests.get(a),
                screen_row=_screen_rows.get(str(a), _screen_missing),
            ),
            {"attribute": a, "assessable": False, "reason": "Could not assess."},
            degraded=degradations,
            label=f"per_variable[{a}]",
        )
        for a in usable
    ]

    # G-06: a declared sampling design, read beside each row (added keys only).
    _design_w = inputs.get("weight_column") or inputs.get("weightColumn")
    _design_c = inputs.get("cluster_column") or inputs.get("clusterColumn")
    if _design_w or _design_c:
        for _row in per_variable:
            if not _row.get("assessable"):
                continue
            _row["design"] = _safe(
                lambda r=_row: _design_reading(
                    _axis_view(r["attribute"])[0],
                    _axis_view(r["attribute"])[1],
                    r,
                    _design_w,
                    _design_c,
                ),
                {"available": False, "reason": "the design reading could not be computed"},
                degraded=degradations,
                label=f"design[{_row.get('attribute')}]",
            )

    # Benjamini-Hochberg FDR correction ACROSS every assessed attribute.
    # Each _per_variable did an independent test; with k attributes the
    # family-wise false-positive probability is ~1-(1-alpha)^k (~34% at
    # k=8). The intersectional path already BH-corrects -- the headline
    # disparate-impact path must too, or it is the dominant spurious
    # "Adverse" driver. Reuse the canonical monotone BH (one source of
    # truth) and overwrite the provisional per-attribute `significant`.
    def _fdr_correct(rows):
        idx = [
            i
            for i, r in enumerate(rows)
            if isinstance(r, dict)
            and r.get("assessable")
            and isinstance(r.get("pValue"), (int, float))
        ]
        if len(idx) < 2:
            return  # nothing to correct (0/1 test): leave as-is
        from vfairness.evaluation.vfairness_metrics._statistics import benjamini_hochberg_correction

        # Gate, then correct. An attribute the omnibus gate rejected
        # (significantRaw False) enters the family at p = 1: it can neither be
        # confirmed nor lower the threshold for the others. Gated-in attributes
        # enter with their pairwise p, corrected since 2026-10-09 for the pair
        # being the most extreme of several. Measured 2026-10-01 on the synthetic
        # pack: entering the gated-out national origin at its selected-pair p
        # (0.010) is what pulled the clean control's age (0.006) under the BH
        # line; entering every attribute at max(pairwise, omnibus) instead
        # silenced it but also missed the planted race penalty (race omnibus
        # p 0.0078 over ten attributes).
        def _family_p(r):
            if not r.get("significantRaw"):
                return 1.0
            # The selection-adjusted pair p (see _per_variable) when present:
            # entering at the plain pair p re-confirmed age on the clean
            # control (BH 0.034, 2026-10-09). Rows from other producers that
            # carry no selection correction keep their own p.
            ps = r.get("pValueSelection")
            return float(ps) if isinstance(ps, (int, float)) else float(r["pValue"])

        pvals = np.array([_family_p(rows[i]) for i in idx], dtype=float)
        res = benjamini_hochberg_correction(pvals, alpha=1.0 - _CI)
        adj = np.asarray(res.adjusted_p_values, dtype=float)
        for j, i in enumerate(idx):
            ap = float(adj[j])
            rows[i]["pValueFamily"] = float(pvals[j])
            rows[i]["pValueAdjusted"] = ap
            # `<=` (not the canonical strict `<`) so a hypothesis exactly
            # at the FDR boundary is still rejected (BH 1995 is inclusive).
            #
            # AND the pre-correction verdict. The correction may only WITHDRAW
            # a confirmation, never grant one the omnibus gate refused: this
            # line used to read `ap <= alpha` alone, which overwrote the gate.
            # Measured 2026-10-01 on the clean synthetic control: national
            # origin was gated out (omnibus p 0.31, significantRaw False) and
            # came back significant=True, critical, after correction.
            rows[i]["significant"] = bool(rows[i].get("significantRaw")) and bool(ap <= (1.0 - _CI))
        # Recompute the four-fifths tone with the corrected significance so
        # severity never rests on an uncorrected test.
        for i in idx:
            r = rows[i]
            wr = next(
                (
                    gr["rate"]
                    for gr in (r.get("groups") or [])
                    if gr.get("label") == r.get("worstGroup")
                ),
                None,
            )
            br = max(
                (
                    gr["rate"]
                    for gr in (r.get("groups") or [])
                    if isinstance(gr.get("rate"), (int, float))
                ),
                default=0.0,
            )
            ffb = r.get("fourFifthsBasis")
            if isinstance(ffb, dict) and isinstance(r.get("fourFifthsRatio"), (int, float)):
                # The screen's pair, as in _per_variable.
                r["tone"] = _worst_tone(
                    _tone(r.get("gap") or 0.0),
                    _disparity_tone(
                        float(r["fourFifthsRatio"]),
                        bool(r["significant"]),
                        float(ffb["lowestRate"]),
                        float(ffb["comparatorRate"]),
                        framework=framework,
                        effect_size_h=float(r.get("effectSizeH") or 0.0),
                    ),
                )
            elif "fourFifthsBasis" in r:
                # No ratio was read: the tone is the gap's alone.
                r["tone"] = _tone(r.get("gap") or 0.0)
            elif wr is not None:
                r["tone"] = _worst_tone(
                    _tone(r.get("gap") or 0.0),
                    _disparity_tone(
                        r.get("fourFifthsRatio") or 0.0,
                        bool(r["significant"]),
                        float(wr),
                        float(br),
                        framework=framework,
                        effect_size_h=float(r.get("effectSizeH") or 0.0),
                    ),
                )
            # An UNCONFIRMED gap is a watch item, never a critical finding, in
            # every framework. 29 CFR 1607.4(D), the rule the US-employment
            # screen cites: "Greater differences in selection rate may not
            # constitute adverse impact where the differences are based on
            # small numbers and are not statistically significant." Before
            # this cap, a 27-person group below the 0.50 ratio, or any gap of
            # 20 points, read critical with no confirmation, and the clean
            # synthetic control was "Not fit to deploy" (2026-10-01).
            if not r["significant"] and r.get("tone") == "critical":
                r["tone"] = "warn"
                r["toneCappedUnconfirmed"] = True

    _safe(lambda: _fdr_correct(per_variable), None, degraded=degradations, label="per_variable_fdr")

    # CONFOUND FLAGGING (T2.3, dataset-agnostic, stratification-based).
    # For each protected attribute X with an adverse-impact tone, check
    # whether its disparity is largely mediated by another protected
    # attribute Y. The stratified gap averages the within-Y-stratum
    # X-disparity weighted by stratum size (not Mantel-Haenszel weighting;
    # no test, no interval, G-20). When the
    # stratified gap shrinks by >= 70% relative to the marginal gap, X is
    # tagged ``confoundedBy: [{attribute, reductionPct, ...}]`` so the
    # GUI can render the dependency ("religion's disparity is mediated
    # by race") instead of presenting the marginal finding as primary.
    def _stratified_gap(
        attr_x: str, worst_x: str, best_x: str, attr_y: str
    ) -> Optional[Dict[str, float]]:
        if attr_x not in work_all.columns or attr_y not in work_all.columns:
            return None
        # PAIRWISE rows: both attributes recorded (regression R-B1). Not the
        # complete-row frame, which would also require every OTHER attribute.
        w_xy, yp_xy, _ = _axis_view(attr_x, attr_y)
        n_ = min(len(w_xy), len(yp_xy))
        if n_ == 0:
            return None
        xs = w_xy[attr_x].astype("string").fillna("missing").to_numpy()[:n_]
        ys = w_xy[attr_y].astype("string").fillna("missing").to_numpy()[:n_]
        yp = np.asarray(yp_xy[:n_], dtype=float)
        m_w = xs == worst_x
        m_b = xs == best_x
        if m_w.sum() < 20 or m_b.sum() < 20:
            return None
        marginal_gap = float(yp[m_b].mean() - yp[m_w].mean())
        if marginal_gap <= 0:
            return None
        weighted_gap = 0.0
        total_w = 0
        for y_val in np.unique(ys):
            mask_y = ys == y_val
            mw = mask_y & m_w
            mb = mask_y & m_b
            if mw.sum() < 10 or mb.sum() < 10:
                continue
            stratum_n = int(mask_y.sum())
            gap = float(yp[mb].mean() - yp[mw].mean())
            weighted_gap += gap * stratum_n
            total_w += stratum_n
        if total_w == 0:
            return None
        stratified_gap = weighted_gap / total_w
        return {
            "marginalGap": marginal_gap,
            "stratifiedGap": stratified_gap,
            "reductionPct": float(
                100 * (1.0 - stratified_gap / marginal_gap) if marginal_gap > 0 else 0.0
            ),
        }

    # adjustedDisparity rows accumulate alongside the confound flags so a
    # single stratification pass covers both T2.3 (confound flag) and T3
    # (residualised demographic parity).
    adjusted_disparity: List[Dict[str, Any]] = []

    def _stratified_readings(
        attr_x: str, focal: str, reference: str, others: List[str]
    ) -> List[Dict[str, Any]]:
        """G-20: the library's stratified reading of one gap over each other attribute.

        ``stratified_disparity`` per stratifier (Mantel-Haenszel difference,
        ratio and odds ratio with intervals, the CMH and Breslow-Day tests, the
        reversal flag and the shortfall), with the two tests corrected across
        the stratifiers read for this attribute. Pooled and stratified always
        come together. A stratifier whose rows hold fewer than 20 of either
        group is reported as could not check, never dropped.
        """
        from vfairness.evaluation.vfairness_metrics.stratified import (
            correct_across,
            stratified_disparity,
        )

        out: List[Dict[str, Any]] = []
        for attr_y in others:
            if attr_y == attr_x or attr_y not in work_all.columns:
                continue
            w_xy, yp_xy, _ = _axis_view(attr_x, attr_y)
            n_ = min(len(w_xy), len(yp_xy))
            xs = w_xy[attr_x].astype("string").fillna("missing").to_numpy()[:n_]
            ys = w_xy[attr_y].astype("string").fillna("missing").to_numpy()[:n_]
            yp = np.asarray(yp_xy[:n_], dtype=float)
            n_f, n_r = int((xs == focal).sum()), int((xs == reference).sum())
            if n_f < 20 or n_r < 20:
                out.append(
                    {
                        "available": False,
                        "status": "could_not_check",
                        "stratifier": attr_y,
                        "focal_group": focal,
                        "reference_group": reference,
                        "reason": f"fewer than 20 rows of '{focal}' or '{reference}' "
                        f"where {attr_y} is recorded ({n_f} and {n_r})",
                    }
                )
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = stratified_disparity(yp, xs, ys, focal=focal, reference=reference)
            res["stratifier"] = attr_y
            out.append(res)
        correct_across(out, alpha=0.05, correction="benjamini_hochberg")
        return out

    def _reversal_summary(readings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """The reversal over an attribute's stratified readings, for one line on screen.

        ``flag`` only when the library's flag stands after the correction
        across stratifiers; ``estimatesReverse`` when the pooled and the
        Mantel-Haenszel estimates point in opposite directions in any reading,
        shown or not, so a Simpson pattern is always named.
        """
        read = [r for r in readings if r.get("available")]
        flagged = [r for r in read if (r.get("reversal") or {}).get("flag")]
        rev_est = [r for r in read if (r.get("reversal") or {}).get("estimates_reverse")]
        candidates = flagged or rev_est
        if not candidates:
            return {"flag": False, "kind": None, "estimatesReverse": False}
        pick = candidates[0]
        rv = pick.get("reversal") or {}
        return {
            "flag": bool(rv.get("flag")),
            "kind": rv.get("kind"),
            "estimatesReverse": bool(rv.get("estimates_reverse")),
            "stratifier": pick.get("stratifier"),
            "reading": pick.get("reading"),
        }

    def _flag_confounds(rows):
        idx = [
            i
            for i, r in enumerate(rows)
            if isinstance(r, dict)
            and r.get("assessable")
            and r.get("tone") in ("warn", "critical")
            and r.get("worstGroup")
            and r.get("referenceGroup")
        ]
        for i in idx:
            r = rows[i]
            attr_x = r["attribute"]
            groups = r.get("groups") or []
            best_x = max(
                (g for g in groups if isinstance(g.get("rate"), (int, float))),
                key=lambda g: g["rate"],
                default=None,
            )
            worst_x = r["worstGroup"]
            if best_x is None or best_x.get("label") == worst_x:
                continue
            best_lbl = best_x["label"]
            confounds: List[Dict[str, Any]] = []
            stratified_by_y: List[Tuple[str, float, float]] = []  # (Y, adjusted_gap, reduction_pct)
            marginal_gap_x: Optional[float] = None
            for attr_y in usable:
                if attr_y == attr_x:
                    continue
                stats_ = _stratified_gap(attr_x, worst_x, best_lbl, attr_y)
                if stats_ is None:
                    continue
                marginal_gap_x = stats_["marginalGap"]
                stratified_by_y.append((attr_y, stats_["stratifiedGap"], stats_["reductionPct"]))
                if stats_["reductionPct"] >= 70.0:
                    confounds.append(
                        {
                            "attribute": attr_y,
                            "reductionPct": stats_["reductionPct"],
                            "marginalGap": stats_["marginalGap"],
                            "stratifiedGap": stats_["stratifiedGap"],
                            # G-20a: the gap does not shrink here, it turns
                            # round; "explained" would hide that.
                            "signReversed": bool(stats_["stratifiedGap"] < 0),
                            "method": _CONFOUND_GAP_METHOD,
                        }
                    )
            if confounds:
                confounds.sort(key=lambda d: -d["reductionPct"])
                r["confoundedBy"] = confounds[:3]
            # T3: adjustedDisparity record. The adjusted gap is the
            # per-Y stratified gap closest to zero (the most deconfounded).
            # If even after the strongest single-Y mediation the gap is
            # still material (>= 5 pp either way), the disparity is robust;
            # otherwise it's largely explained by another protected trait
            # and the row should be read with that caveat.
            #
            # G-20 (21 Nov 2026): each per-Y gap is the within-stratum rate
            # difference weighted by stratum SIZE, not Mantel-Haenszel
            # weighting, and nothing here tests it or puts an interval on it.
            # The method was named "stratification_mantel_haenszel_min_pooled"
            # and the 5-point bar was called "significant", which a reader took
            # for a statistical test. ``material`` carries the bar now;
            # ``significant`` stays, with the same value, as a deprecated alias
            # for one release so stored readers keep working.
            #
            # G-20a (26 Nov 2026): the gaps are SIGNED (best minus worst
            # group, so negative means the worst group is ahead within the
            # strata). The bar and the tone compared the signed gap, so a
            # gap that reversed to 5.7 points the other way read "not
            # material", and the smallest signed gap was picked, so a
            # reversal always won. Both now read the size of the gap, the
            # sign is reported as ``signReversed``, and the library's
            # stratified reading (Mantel-Haenszel with intervals, CMH,
            # Breslow-Day, the reversal flag and the shortfall) is attached.
            if stratified_by_y and marginal_gap_x is not None:
                strongest = min(stratified_by_y, key=lambda t: abs(t[1]))
                adjusted_gap = float(strongest[1])
                size = abs(adjusted_gap)
                adj_tone = "critical" if size >= 0.20 else "warn" if size >= 0.05 else "pass"
                material = size >= 0.05
                readings = _safe(
                    lambda: _stratified_readings(attr_x, worst_x, best_lbl, list(usable)),
                    [],
                    degraded=degradations,
                    label=f"stratified_disparity[{attr_x}]",
                )
                adjusted_disparity.append(
                    {
                        "attribute": attr_x,
                        "focalGroup": worst_x,
                        "referenceGroup": best_lbl,
                        "marginalGap": float(marginal_gap_x),
                        "adjustedGap": adjusted_gap,
                        # Focal minus reference, the library's orientation:
                        # negative means the focal group is behind.
                        "pooledDifference": -float(marginal_gap_x),
                        "adjustedDifference": -adjusted_gap,
                        "signReversed": bool(adjusted_gap < 0 < marginal_gap_x),
                        "strongestMediator": strongest[0],
                        "reductionPct": float(strongest[2]),
                        "perMediator": {t[0]: float(t[1]) for t in stratified_by_y},
                        "tone": adj_tone,
                        # material = the adjusted gap, either way round, still
                        # clears the 5-point materiality bar. A bar, not a test.
                        "material": material,
                        # Deprecated alias of ``material`` (same value), kept
                        # for one release; it never meant a significance test.
                        "significant": material,
                        "method": _ADJUSTED_DISPARITY_METHOD,
                        "methodNote": _ADJUSTED_DISPARITY_METHOD_NOTE,
                        "mediatorsScanned": [t[0] for t in stratified_by_y],
                        "stratified": readings,
                        "reversal": _reversal_summary(readings),
                    }
                )

        # G-20a: a gap that pooling hides, or one that reverses within strata
        # while neither group looks behind in the pool, is never flagged by
        # the loop above, which starts from an adverse pooled tone. Every
        # other assessed attribute is read too, and enters the record only
        # when the library's reversal flag stands after the correction.
        seen = {rows[i]["attribute"] for i in idx}
        for r in rows:
            if not (isinstance(r, dict) and r.get("assessable")) or r.get("attribute") in seen:
                continue
            rated = [g for g in (r.get("groups") or []) if isinstance(g.get("rate"), (int, float))]
            if len(rated) < 2:
                continue
            low = min(rated, key=lambda g: g["rate"])
            high = max(rated, key=lambda g: g["rate"])
            if low.get("label") == high.get("label"):
                continue
            attr_x = r["attribute"]
            readings = _safe(
                lambda a=attr_x, lo=low, hi=high: _stratified_readings(
                    a, str(lo["label"]), str(hi["label"]), list(usable)
                ),
                [],
                degraded=degradations,
                label=f"stratified_disparity[{attr_x}]",
            )
            summary = _reversal_summary(readings)
            if not summary["flag"]:
                continue
            hit = next(x for x in readings if x.get("stratifier") == summary["stratifier"])
            pooled_d = float(hit["pooled"]["difference"]["value"])
            mh_d = float(hit["stratified"]["risk_difference"]["value"])
            adj_size = abs(mh_d)
            adjusted_disparity.append(
                {
                    "attribute": attr_x,
                    "focalGroup": str(low["label"]),
                    "referenceGroup": str(high["label"]),
                    "marginalGap": -pooled_d,
                    "adjustedGap": -mh_d,
                    "pooledDifference": pooled_d,
                    "adjustedDifference": mh_d,
                    "signReversed": bool(pooled_d * mh_d < 0),
                    "strongestMediator": summary["stratifier"],
                    "reductionPct": 0.0,
                    "tone": "critical"
                    if adj_size >= 0.20
                    else "warn"
                    if adj_size >= 0.05
                    else "pass",
                    "material": adj_size >= 0.05,
                    "significant": adj_size >= 0.05,
                    "method": _REVERSAL_ONLY_METHOD,
                    "methodNote": _REVERSAL_ONLY_METHOD_NOTE,
                    "mediatorsScanned": [x.get("stratifier") for x in readings],
                    "stratified": readings,
                    "reversal": summary,
                }
            )

    _safe(
        lambda: _flag_confounds(per_variable),
        None,
        degraded=degradations,
        label="per_variable_confound_flag",
    )

    # G-21: the widest gap per attribute, split over the declared legitimate
    # factors; nothing above moves.
    _legit_factors = [
        str(c)
        for c in (inputs.get("legitimate_factors") or inputs.get("legitimateFactors") or [])
        if str(c) in work_all.columns and str(c) not in usable and str(c) != str(pred_col)
    ]
    legitimate_decomposition = _safe(
        lambda: _legitimate_decomposition(
            per_variable, _axis_view, _legit_factors, adjusted_disparity, min_group
        ),
        {"available": False, "reason": "The legitimate-factor decomposition could not run."},
        degraded=degradations,
        label="legitimate_decomposition",
    )

    # G-42: trimmed-mean divergence flag. When a continuous score exists,
    # recompute each assessed attribute's selection-rate gap after
    # dropping each group's extreme 5 percent of scores (2.5% per tail).
    # When the trimmed gap diverges from the raw gap by more than 20%
    # relative, the row gets a robustnessNote: part of the headline gap
    # rides on extreme-score rows (data-entry outliers or a thin tail).
    # Purely additive: tones and significance never move here.
    def _trimmed_divergence() -> None:
        score_col = model_score["column"]
        if not score_col or score_col not in work_all.columns:
            return
        sp = pd.to_numeric(work_all[score_col], errors="coerce")
        if sp.notna().mean() < 0.5 or sp.nunique() < 5:
            return
        for r in per_variable:
            if not isinstance(r, dict) or not r.get("assessable"):
                continue
            raw_gap = r.get("gap")
            # Gaps below one point have no meaningful relative reading.
            if not isinstance(raw_gap, (int, float)) or abs(raw_gap) < 0.01:
                continue
            # The same rows the row's own gap was measured on (regression R-B1).
            w_a, yp_a, _ = _axis_view(r["attribute"])
            sv = pd.to_numeric(w_a[score_col], errors="coerce").to_numpy(dtype=float)
            g = w_a[r["attribute"]].astype("string").fillna("missing").to_numpy()
            n = min(len(g), len(yp_a), len(sv))

            def _trimmed_rate(lbl, g=g, n=n, sv=sv, yp_a=yp_a):
                mask = g[:n] == lbl
                s_g = sv[:n][mask]
                y_g = np.asarray(yp_a[:n], dtype=float)[mask]
                fin = np.isfinite(s_g)
                s_g, y_g = s_g[fin], y_g[fin]
                if len(s_g) < 40:  # a 2.5% tail needs rows to trim
                    return None
                lo, hi = np.quantile(s_g, [_TRIM_TAIL, 1.0 - _TRIM_TAIL])
                keep = (s_g >= lo) & (s_g <= hi)
                if int(keep.sum()) < 20:
                    return None
                return float(y_g[keep].mean())

            t_ref = _trimmed_rate(r.get("referenceGroup"))
            t_worst = _trimmed_rate(r.get("worstGroup"))
            if t_ref is None or t_worst is None:
                continue
            trimmed_gap = float(t_ref - t_worst)
            r["trimmedGap"] = trimmed_gap
            # READINESS-6, 2026-09-10. `rel = |trimmed - raw| / max(|raw|, 1e-9)`
            # is a RELATIVE change against a baseline that is routinely near
            # zero, which is the shape that prints "-20,000,000,000% improvement"
            # elsewhere. When the raw gap is ~0, any movement at all clears the
            # 20% bar and the note fires saying the gap "moves from 0 to 0".
            #
            # A relative change needs a baseline big enough to be a baseline. The
            # absolute floor below is deliberately the same order as the smallest
            # gap anyone would act on: a movement of less than half a percentage
            # point is not outlier sensitivity worth telling a reader about,
            # whatever it is as a ratio of nearly nothing.
            if abs(float(raw_gap)) < _TRIM_MIN_BASELINE:
                continue
            rel = abs(trimmed_gap - float(raw_gap)) / abs(float(raw_gap))
            if rel > _TRIM_DIVERGENCE:
                r["robustnessNote"] = (
                    "Outlier sensitivity: after dropping each group's "
                    f"extreme 5 percent of '{score_col}' scores, the "
                    "selection-rate gap moves from "
                    f"{float(raw_gap) * 100:.0f} to "
                    f"{trimmed_gap * 100:.0f} points "
                    f"({rel * 100:.0f}% relative change). Part of the "
                    "headline gap rides on extreme-score rows; check "
                    "those rows for data-entry outliers before acting "
                    "on the exact gap size."
                )

    _safe(_trimmed_divergence, None, degraded=degradations, label="trimmed_gap_robustness")

    # rigorous metric cards via FairnessAnalyzer (bootstrap CIs) -- computed
    # for EVERY assessable attribute, not just the first. A model can be fair
    # on gender and severely biased on disability/national-origin; scanning
    # only usable[0] is exactly why Pulse missed most implanted biases. Same
    # FairnessAnalyzer + compute_effect_sizes the Navigator's
    # vfairness_compute_metrics handler uses (one source of truth).
    LABEL_DEPENDENT = {
        "equalized_odds_difference",
        "equal_opportunity_difference",
        "predictive_parity_difference",
        "mae_parity_difference",
        "rmse_parity_difference",
    }

    def _cards_for(attr: str) -> List[Dict[str, Any]]:
        from vfairness.evaluation.vfairness_metrics.analyzer import (
            FairnessAnalyzer,
            MetricResult,
        )

        # The rows where THIS attribute is recorded (regression R-B1). The
        # local names shadow the complete-row arrays on purpose, so no line
        # below can reach for the wrong rows.
        w_a, y_pred, y_true = _axis_view(attr)
        sens = w_a[attr].astype("string").fillna("missing").to_numpy()
        n = min(len(sens), len(y_pred))
        yt = y_true[:n] if y_true is not None else y_pred[:n]
        an = FairnessAnalyzer(yt, y_pred[:n], sens[:n], min_group_size=_MIN_GROUP)
        allm = an.compute_all_metrics(include_ci=True, n_bootstrap=_BOOTSTRAP, confidence_level=_CI)
        # Effect sizes (Cohen's h on the disparity) so a tiny-but-significant
        # gap is not over-sold and a large practical gap is never buried --
        # exactly the helper the Navigator metrics handler calls.
        eff: Dict[str, Any] = {}
        try:
            from vfairness.evaluation.vfairness_metrics.classification import compute_effect_sizes

            eff = compute_effect_sizes(yt, y_pred[:n], sens[:n]) or {}
        except Exception:  # noqa: BLE001 -- effect size is additive, never fatal
            eff = {}
        n_without_label = 0
        if labels_partial:
            # The label-dependent cards read only the rows with a recorded
            # label; the decision-only cards above keep every row.
            w_l, yp_l, yt_l_opt = _label_view(attr)
            yt_l = yt_l_opt if yt_l_opt is not None else yp_l
            sens_l = w_l[attr].astype("string").fillna("missing").to_numpy()
            n_l = min(len(sens_l), len(yp_l))
            n_without_label = int(n - n_l)
            an_l = FairnessAnalyzer(yt_l[:n_l], yp_l[:n_l], sens_l[:n_l], min_group_size=_MIN_GROUP)
            allm_l = an_l.compute_all_metrics(
                include_ci=True, n_bootstrap=_BOOTSTRAP, confidence_level=_CI
            )
            allm = {k: (allm_l.get(k, v) if k in LABEL_DEPENDENT else v) for k, v in allm.items()}
            try:
                eff_l = compute_effect_sizes(yt_l[:n_l], yp_l[:n_l], sens_l[:n_l]) or {}
            except Exception:  # noqa: BLE001 -- effect size is additive, never fatal
                eff_l = {}
            if isinstance(eff, dict) and isinstance(eff_l, dict):
                eff = {
                    **eff,
                    **{k: v for k, v in eff_l.items() if k in LABEL_DEPENDENT},
                }
        out = []
        for name, res in allm.items():
            val = res.value if isinstance(res, MetricResult) else res
            ci = getattr(res, "confidence_interval", (float("nan"), float("nan")))
            needs_truth = name in LABEL_DEPENDENT
            uncomputable_no_truth = needs_truth and not has_truth
            is_nan = val != val
            computable = (not uncomputable_no_truth) and (not is_nan)
            if uncomputable_no_truth:
                note = (
                    "Cannot be calculated: this compares decisions against "
                    "the real outcome, and this dataset has no ground-truth "
                    "labels. Re-run with an outcome column to see it."
                )
            elif is_nan:
                note = (
                    "Cannot be calculated on this data (no group cleared "
                    "the minimum size, or the metric is undefined here)."
                )
            else:
                note = ""
            es = eff.get(name) if isinstance(eff, dict) else None
            out.append(
                {
                    "key": f"{attr}::{name}",
                    "metric": name,
                    "label": name.replace("_", " ").title(),
                    "attribute": attr,
                    "labelDependent": needs_truth,
                    # G-44: the metric's ethical stance (worldview it encodes);
                    # None for a metric not in the explicit map, never a guess.
                    "stance": _METRIC_STANCE.get(name),
                    "value": None if not computable else float(val),
                    "ciLow": None if (not computable or ci[0] != ci[0]) else float(ci[0]),
                    "ciHigh": None if (not computable or ci[1] != ci[1]) else float(ci[1]),
                    "effectSize": (
                        float(es)
                        if isinstance(es, (int, float))
                        else (es if isinstance(es, dict) else None)
                    ),
                    "computable": computable,
                    "note": note,
                    **(
                        {"rowsWithoutLabelLeftOut": n_without_label}
                        if labels_partial and needs_truth
                        else {}
                    ),
                }
            )
        return out

    metrics: List[Dict[str, Any]] = []
    for a in usable:
        metrics.extend(
            _safe(lambda a=a: _cards_for(a), [], degraded=degradations, label=f"metric_cards[{a}]")
        )
    # Worst disparity first so the real issue leads, not alphabetical noise.
    metrics.sort(key=lambda m: abs(m.get("value") or 0.0), reverse=True)

    # 4. bias taxonomy + proxies + intersectional + recommendations
    def _bias():
        from vfairness.preprocessing.bias_detection.detector import BiasDetector

        # The detector is told what Pulse already knows (G-57, G-03): which
        # decision is favourable, when the caller declared it, and the minimum
        # group size this run resolved, with one correction across the audit.
        # ``work[pred_col]`` holds the decision as coded before the polarity
        # flip, so the favourable value there is 0 under positive_unfavorable.
        _fav: Dict[str, Any] = {}
        _declared_polarity = bool(
            inputs.get("outcome_polarity") or inputs.get("outcomePolarity")
        ) or bool((decision_coding.get("decision") or {}).get("declared"))
        if _declared_polarity and pred_col in work.columns:
            _vals = set(pd.to_numeric(work[pred_col], errors="coerce").dropna().unique())
            if _vals and _vals <= {0, 1}:
                # Two declared states, written out: 1 is the favourable decision
                # unless the caller declared 1 to be the adverse one.
                if polarity_flipped:
                    _fav[str(pred_col)] = 0
                else:
                    _fav[str(pred_col)] = 1
        # G-27: the decision column is the model's decisions and the label
        # column, when Pulse has one, the recorded labels; the detector tests
        # both and says which one each disparity was measured in. The label
        # was coded with the same polarity as the decision.
        _label = str(label_col) if has_truth and label_col in work.columns else None
        if _label is not None and str(pred_col) in _fav:
            _lvals = set(pd.to_numeric(work[_label], errors="coerce").dropna().unique())
            if _lvals and _lvals <= {0, 1}:
                _fav[_label] = _fav[str(pred_col)]
        # G-19: factors the caller declared legitimate are conditioned on, and
        # each outcome disparity carries the conditional reading beside it.
        _legit = [
            str(c)
            for c in (inputs.get("legitimate_factors") or inputs.get("legitimateFactors") or [])
            if str(c) in work.columns
            and str(c) not in usable
            and str(c) not in (str(pred_col), _label)
        ]
        det = BiasDetector(
            work,
            protected_attributes=usable,
            prediction_column=pred_col,
            label_column=_label,
            legitimate_factors=_legit or None,
            favourable_values=_fav or None,
            config={
                "min_group_size": _resolve_min_group(inputs),
                "correction_scope": "audit",
            },
        )
        # The subgroup scan runs as Pulse's own stage (cohorts.selectionScan),
        # so it is not run a second time inside the detector.
        rep = det.full_audit(include_intersectional=True, include_subgroups=False)
        return rep.to_dict() if hasattr(rep, "to_dict") else {}

    _p(3, "Detecting bias patterns and group disparity", 52)
    bias_report = _safe(_bias, {}, degraded=degradations, label="bias_taxonomy")
    bias_findings: List[Dict[str, Any]] = []
    bias_types: List[str] = []
    # Every taxonomy category the BiasDetector report exposes -- historical,
    # representation, disparity, proxy, AND aggregation / measurement / label
    # / sampling / temporal when present. The old hard-coded 4-category,
    # 6-per-category cap silently dropped most implanted mechanisms; iterate
    # all *_findings and keep up to 40 per category (effectively all, with a
    # blow-up guard on pathological high-dimensional inputs).
    finding_kinds = [
        k for k in (bias_report or {}) if isinstance(k, str) and k.endswith("_findings")
    ]
    # Stable, meaningful order; any extra kinds the library adds still run.
    _kind_order = [
        "historical_findings",
        "representation_findings",
        "disparity_findings",
        "proxy_findings",
        "aggregation_findings",
        "measurement_findings",
        "label_findings",
        "sampling_findings",
        "temporal_findings",
    ]
    finding_kinds.sort(key=lambda k: (_kind_order.index(k) if k in _kind_order else 99, k))
    for kind in finding_kinds:
        for _rec_index, f in enumerate((bias_report.get(kind) or [])[:40]):
            t = kind[: -len("_findings")]
            bias_types.append(t)
            fd = f if isinstance(f, dict) else {}

            # Disparity findings (StatisticalDisparityResult.to_dict) carry no
            # description/message/summary -- the old code fell through to
            # str(f), which dumped the raw dict ("{'feature': ..., 'pvalue':
            # 0.0, ...}") into the user-facing `plain` text and got truncated
            # mid-word at [:300]. Build a clean sentence AND a structured
            # statisticalTest the UI can render as a visualization instead.
            stat_test = None
            msg: str
            not_run_reason: Optional[str] = None
            if fd.get("disparity_type") and fd.get("test_name"):
                priv = fd.get("privileged_group")
                disadv = fd.get("disadvantaged_group")
                feat = fd.get("feature") or "this feature"
                attr_name = fd.get("protected_attribute") or "the protected attribute"
                eff = fd.get("effect_interpretation") or ""
                pv = fd.get("pvalue")
                p_phrase = (
                    "p < 0.001"
                    if isinstance(pv, (int, float)) and pv < 0.001
                    else f"p = {pv:.3f}"
                    if isinstance(pv, (int, float))
                    else ""
                )
                _where = fd.get("measured_in")
                msg = (
                    f"{feat}{' (' + str(_where) + ')' if _where else ''} differs across "
                    f"{attr_name} "
                    f"({fd.get('test_name')}"
                    f"{', ' + str(eff).strip() + ' effect' if eff else ''}"
                    f"{', ' + p_phrase if p_phrase else ''}). "
                    + (
                        f"Most favoured: {priv}; least favoured: {disadv}."
                        if priv and disadv
                        else ""
                    )
                ).strip()
                stat_test = {
                    "feature": fd.get("feature"),
                    "protectedAttribute": fd.get("protected_attribute"),
                    "disparityType": fd.get("disparity_type"),
                    "testName": fd.get("test_name"),
                    "testStatistic": fd.get("test_statistic"),
                    "pValue": pv,
                    "significance": fd.get("significance"),
                    "effectSize": fd.get("effect_size"),
                    "effectSizeType": fd.get("effect_size_type"),
                    "effectInterpretation": eff or None,
                    "privilegedGroup": priv,
                    "disadvantagedGroup": disadv,
                    "disparityMagnitude": fd.get("disparity_magnitude"),
                    "adjustedPValue": fd.get("adjusted_pvalue"),
                    "correctionMethod": fd.get("correction_method"),
                    "familySize": fd.get("family_size"),
                    "confidenceInterval": fd.get("confidence_interval"),
                    "directionBasis": fd.get("direction_basis"),
                    "referenceGroup": fd.get("reference_group"),
                    "measuredIn": fd.get("measured_in"),
                    "conditionalReadings": fd.get("conditional_readings"),
                }
            else:
                from vfairness.operations.reporting.compliance import _UNASSESSED_SEVERITIES

                raw_msg = fd.get("description") or fd.get("message") or fd.get("summary")
                _state = str(
                    fd.get("severity") or fd.get("risk_level") or fd.get("risk") or ""
                ).lower()
                if not raw_msg and _state.split(".")[-1] in _UNASSESSED_SEVERITIES:
                    # A finding with no verdict detected nothing (follow-ups 4,
                    # 2026-11-29). The fallback below read "Representation bias
                    # detected in group." for a representation check that never
                    # ran, and the opinion printed it before "could not be
                    # assessed". Worded as the proxy screen's refusal is, with
                    # the reason the producer recorded.
                    not_run_reason = (
                        str(
                            fd.get("chi_squared_not_run_reason")
                            or fd.get("not_graded_reason")
                            or "no reason was recorded"
                        )
                        .strip()
                        .rstrip(".")
                    )
                    msg = (
                        f"The {t.replace('_', ' ')} check did not run"
                        + (f" for '{fd['attribute']}'" if fd.get("attribute") else "")
                        + f": {not_run_reason}."
                    )
                elif not raw_msg:
                    # Last-resort: never serialize a raw dict into the UI.
                    msg = (
                        f"{t.capitalize()} bias detected"
                        + (f" in {fd['attribute']}" if fd.get("attribute") else "")
                        + "."
                    )
                else:
                    msg = str(raw_msg)

            # Group membership names can arrive either as bare strings or as
            # {"group": "...", ...} dicts depending on the finding kind.
            def _group_names(items: Any) -> List[str]:
                out: List[str] = []
                for g in items or []:
                    if isinstance(g, dict):
                        name = g.get("group") or g.get("label") or g.get("name")
                        if name is not None:
                            out.append(str(name))
                    else:
                        out.append(str(g))
                return out

            # Severity: prefer an explicit `severity`; otherwise fall back to
            # the finding's own risk vocabulary. Historical patterns
            # (HistoricalPatternResult.to_dict) carry NO `severity` key -- they
            # expose `risk_level` (critical/high/medium/low). The old code
            # `fd.get("severity", "warn")` therefore hardcoded EVERY historical
            # finding to "warn", silently downgrading HIGH/CRITICAL patterns
            # such as Geographic Redlining so they ranked below ordinary
            # warnings and were visually buried in the bias taxonomy. Pass the
            # real risk word through (the frontend sevRank understands
            # critical/high/medium/low) so redlining surfaces at its true
            # severity in the Historical bias section.
            _sev_raw = fd.get("severity") or fd.get("risk_level") or fd.get("risk") or "warn"
            # Resolve a structured historical-discrimination pattern for this
            # finding when its (attribute, domain) matches a documented
            # precedent (race+lending => redlining, age+hiring => ADEA, ...).
            # Findings of kind "historical" that already carry a pattern_type
            # populate the envelope from their own dict so the UI never has
            # to keyword-match evidence text for redlining etc. either.
            _attr_for_pat = fd.get("attribute") or fd.get("feature")
            _hist_pat = None
            try:
                from vfairness.preprocessing.bias_detection.historical import (
                    _classify_attribute_classes,
                    attribute_historical_pattern,
                )

                _hist_pat = attribute_historical_pattern(_attr_for_pat, domain, jurisdiction)
            except Exception:
                _hist_pat = None

                def _classify_attribute_classes(  # local no-op fallback
                    name: Optional[str],
                ) -> List[str]:
                    return []

            if t == "historical" and fd.get("pattern_type"):
                # Native HistoricalPatternResult: surface its own label /
                # context / citations so the UI flag is populated even when
                # there is no (attribute, domain) entry in the lookup.
                _classes_for_pat = _classify_attribute_classes(_attr_for_pat)
                _hist_pat = {
                    "pattern_id": (
                        str(fd.get("pattern_type") or "").strip().lower().replace(" ", "_")
                        or "historical_pattern"
                    ),
                    "label": fd.get("pattern_type") or "Historical pattern",
                    "summary": (fd.get("historical_context") or fd.get("description") or ""),
                    "citations": fd.get("citations") or [],
                    # Every class the name carries, never a pick between two:
                    # 'race_age_group' is race AND age, and naming one of them
                    # reintroduced the ambiguity attribute_historical_pattern
                    # refuses. One class is named; several leave it None.
                    "attribute_class": (
                        _classes_for_pat[0]
                        if len(_classes_for_pat) == 1
                        else None
                        if _classes_for_pat
                        else "unknown"
                    ),
                    "attribute_classes_matched": list(_classes_for_pat),
                    "domain": str(domain or "").strip().lower(),
                    "jurisdiction": jurisdiction or "",
                    **(
                        {"affected_groups": fd.get("affected_groups")}
                        if fd.get("affected_groups")
                        else {}
                    ),
                }
            bias_findings.append(
                {
                    "type": t,
                    "plain": str(msg)[:300],
                    "severity": str(_sev_raw).lower().split(".")[-1],
                    # Structured statistical test for disparity findings so the UI
                    # renders a visualization, not a raw dict. None for other kinds.
                    "statisticalTest": stat_test,
                    # Per-variable detail so the UI can group by bias type and
                    # render the group distribution graphically on hover. Kept
                    # camelCase to match the rest of the Pulse contract.
                    # Historical findings key the column as `feature`, not
                    # `attribute`; fall back so the UI ties e.g. Geographic
                    # Redlining to `zip_code` instead of rendering it unattributed.
                    "attribute": _attr_for_pat,
                    "groupDistributions": fd.get("group_distributions") or {},
                    "representationRatios": fd.get("representation_ratios") or {},
                    "underrepresentedGroups": _group_names(fd.get("underrepresented_groups")),
                    "overrepresentedGroups": _group_names(fd.get("overrepresented_groups")),
                    # Structured historical-pattern envelope (None when the
                    # combination has no documented precedent). The frontend keys
                    # the "Historical pattern" channel off this flag instead of
                    # regex-matching evidence text, so race/age/gender findings
                    # in regulated domains no longer fall through to disparity-
                    # only labelling.
                    "historicalPattern": _hist_pat,
                    # G-52: the library record this finding came from; read and
                    # removed by the remedy annotation before the output.
                    "_recordId": f"{t}:{_rec_index}",
                    # Why a finding with no verdict never ran, for the opinion's
                    # scope limitation (follow-ups 4).
                    **({"notAssessedReason": not_run_reason} if not_run_reason else {}),
                }
            )

    # 4a. selection-rate disparity matrix (jurisdiction-NEUTRAL). Pure
    #     descriptive group x group ratio + difference + per-group CI. The
    #     legal interpretation (US four-fifths vs EU proportionality) is
    #     applied later by the verdict engine, never baked into the metric.
    def _disp():
        from vfairness.evaluation.vfairness_metrics import selection_rate_disparity_matrix

        out = {}
        for a in usable:
            # The rows where THIS attribute is recorded (regression R-B1).
            w_a, yp_a, _ = _axis_view(a)
            sens = w_a[a].astype("string").fillna("missing").to_numpy()
            n = min(len(sens), len(yp_a))
            out[a] = selection_rate_disparity_matrix(yp_a[:n], sens[:n])
        return out

    disparity_matrix = _safe(_disp, {}, degraded=degradations, label="disparity_matrix")

    # 4b. proxy / correlation screen (same vfairness functions the Navigator
    #     proxy handler uses). Folds into bias_types so the intervention
    #     engine recommends proxy mitigation when stand-ins exist.
    _p(4, "Screening for proxy and redundant-encoding leakage", 65)
    proxies = _safe(
        lambda: _proxies(
            # Every decided row, NOT the complete-row frame: each pair is read
            # where its own attribute is recorded (2026-11-30). On the
            # recruitment fixture the complete rows were 204 of 2,700 and the
            # gender stand-in employment_gap_months was missed.
            work_all,
            usable,
            exclude_cols=exclude_cols,
            y_pred=y_pred_all,
            proxy_candidates=list(schema.get("proxy_candidates") or []),
            pred_col=pred_col,
            label_col=label_col,
            model_output_cols=list(schema.get("model_output") or []),
            # The attribute's own reading, so a synthesised chain states an
            # outcome gap only where one was shown (follow-ups 5).
            outcome_gaps={str(r.get("attribute")): r for r in per_variable if isinstance(r, dict)},
        ),
        {
            "available": False,
            "proxies": [],
            "chains": [],
            "summary": "Proxy analysis could not be computed.",
        },
        degraded=degradations,
        label="proxies",
    )
    if proxies.get("proxies"):
        bias_types.append("proxy")
    # G-25, Pulse half: the proxy-use pass ran in scoring.py (the only place
    # with predict access) and travels on the inputs side-channel, like the
    # counterfactual flips. It only adds keys; no number above changes.
    _pu = inputs.get("_proxy_use")
    if isinstance(_pu, dict) and _pu and isinstance(proxies, dict):
        _attach_proxy_use(proxies, _pu)

    # 4c. temporal / distribution-shift bias (static-snapshot risk screen;
    #     Suresh & Guttag deployment bias, EU AI Act Art. 15(4)).
    def _tdrift():
        from vfairness.preprocessing.bias_detection import detect_temporal_drift

        # Use the BINNED frame (work), not raw df: PSI must be measured on
        # age *bands* etc., never raw dates/ages. Raw near-unique columns
        # produce a degenerate PSI (e.g. 12.08 on raw date_of_birth) that
        # falsely escalates to "critical".
        return detect_temporal_drift(work, usable, prediction=pred_col)

    temporal_drift = _safe(
        _tdrift,
        {"available": False, "reason": "Temporal drift unavailable."},
        degraded=degradations,
        label="temporal_drift",
    )
    if temporal_drift.get("available"):
        for dd in temporal_drift.get("drift") or []:
            if dd.get("severity") in ("warn", "critical"):
                bias_types.append("temporal")
                bias_findings.append(
                    {
                        "type": "temporal",
                        "plain": dd.get("plain", ""),
                        "severity": dd.get("severity", "warn"),
                        "attribute": dd.get("attribute"),
                        "statisticalTest": None,
                        "groupDistributions": {},
                        "representationRatios": {},
                        "underrepresentedGroups": [],
                        "overrepresentedGroups": [],
                    }
                )

    # 4d. specification / learning bias (Jacobs & Wallach 2021): construct
    #     validity, target leakage, proxy target, circular evaluation.
    def _spec():
        from vfairness.preprocessing.bias_detection import detect_specification_bias

        return detect_specification_bias(
            df,
            outcome=(label_col if has_truth else None),
            prediction=pred_col,
            exclude_columns=exclude_cols,
        )

    specification = _safe(
        _spec,
        {"available": False, "reason": "Specification screen failed."},
        degraded=degradations,
        label="specification",
    )
    if specification.get("available"):
        for sf in specification.get("findings") or []:
            bias_types.append("specification")
            bias_findings.append(
                {
                    "type": "specification",
                    "plain": sf.get("plain", ""),
                    "severity": sf.get("severity", "warn"),
                    "attribute": None,
                    "statisticalTest": None,
                    "groupDistributions": {},
                    "representationRatios": {},
                    "underrepresentedGroups": [],
                    "overrepresentedGroups": [],
                }
            )

    # 4c. statistical significance + robustness battery (permutation tests +
    #     subgroup robustness -- same entry points as the Navigator's
    #     statistical_validation / robustness_test handlers).
    _p(5, "Running statistical robustness and confidence intervals", 78)
    statistical = _safe(
        lambda: _statistical(
            work,
            usable,
            y_pred,
            y_true,
            axis_view=_axis_view,
            label_view=(_label_view if labels_partial else None),
        ),
        {"available": False, "perAttribute": []},
        degraded=degradations,
        label="statistical",
    )

    # 4e. group calibration stage (G-12). When the model exposes a
    #     continuous score/probability (same picker the Pareto sweep
    #     uses) AND real ground-truth labels exist, per-group Expected
    #     Calibration Error is a first-class fairness read: a score that
    #     means different things for different groups breaks every
    #     downstream threshold, even when selection rates look clean.
    #     Uses the library's calibration_disparity
    #     (post_processing.calibration) per protected attribute.
    def _calibration():
        score_col = model_score["column"]
        # Read over every decided row (``work_all``); each attribute below
        # takes the rows where IT is recorded (regression R-B1).
        if not score_col or score_col not in work_all.columns:
            return {
                "available": False,
                "reason": (
                    (model_score["reason"] or "No continuous score/probability column found.")
                    + " Group calibration cannot be read without the model's score."
                ),
            }
        if y_true_all is None:
            return {
                "available": False,
                "reason": (
                    "Calibration compares scores against real outcomes; no "
                    "ground-truth column was provided."
                ),
            }
        sp = pd.to_numeric(work_all[score_col], errors="coerce")
        if sp.notna().mean() < 0.5 or sp.nunique() < 5:
            return {
                "available": False,
                "reason": (
                    f'"{score_col}" is not a usable continuous score, so '
                    "group calibration cannot be read."
                ),
            }
        s = sp.to_numpy(dtype=float)
        # Scores must be probabilities in [0, 1]; min-max rescale a raw
        # score once and disclose it (per-group ECE gaps survive a
        # monotone rescale far better than a silent refusal would).
        rescaled = False
        finite = s[np.isfinite(s)]
        if len(finite) == 0:
            return {"available": False, "reason": (f'"{score_col}" has no finite values.')}
        s_lo, s_hi = float(finite.min()), float(finite.max())
        if s_lo < 0.0 or s_hi > 1.0:
            span = s_hi - s_lo
            s = ((s - s_lo) / span) if span > 0 else np.zeros_like(s)
            rescaled = True
        # Calibration compares the RAW score to the RAW outcome. y_true
        # was polarity-normalized above (1 == favorable); undo the flip
        # so an adverse-positive system's score is read against the
        # event it actually predicts.
        y_cal_all = (1 - y_true_all) if polarity_flipped else y_true_all
        from vfairness.post_processing.calibration.metrics import (
            calibration_disparity,
        )

        per_attr: List[Dict[str, Any]] = []
        for attr in usable:
            # Calibration reads the outcome: only rows that recorded one.
            keep_a = _axis_rows(attr) & label_known_all
            sens = work_all[attr].astype("string").fillna("missing").to_numpy()[keep_a]
            s_a = s[keep_a]
            y_cal = y_cal_all[keep_a]
            n = min(len(sens), len(s_a), len(y_cal))
            mask = np.isfinite(s_a[:n])
            if int(mask.sum()) < 10:
                continue
            yt_ = y_cal[:n][mask]
            sp_ = np.clip(s_a[:n][mask], 0.0, 1.0)
            sv_ = sens[:n][mask]
            res = _safe(
                lambda yt_=yt_, sp_=sp_, sv_=sv_: calibration_disparity(
                    yt_, sp_, sv_, n_bins=10, min_group_size=min_group
                ),
                None,
                degraded=degradations,
                label=f"calibration[{attr}]",
            )
            if res is None:
                continue
            group_ece = dict(getattr(res, "group_ece", None) or {})
            if len(group_ece) < 2:
                continue
            counts = pd.Series(sv_).value_counts()
            cal_groups = [
                {"group": str(gk), "ece": float(ge), "n": int(counts.get(gk, 0))}
                for gk, ge in group_ece.items()
            ]
            cal_groups.sort(key=lambda d: d["ece"], reverse=True)
            max_gap = float(getattr(res, "ece_disparity", 0.0) or 0.0)
            cal_tone = "critical" if max_gap >= 0.10 else "warn" if max_gap >= 0.05 else "pass"
            worst_g = str(
                getattr(res, "most_miscalibrated_group", "")
                or (cal_groups[0]["group"] if cal_groups else "")
            )
            best_g = str(getattr(res, "least_miscalibrated_group", "") or "")
            worst_e = float(group_ece.get(worst_g, 0.0) or 0.0)
            plain = (
                f'For "{attr}", the score is least trustworthy for '
                f'"{worst_g}": its average calibration error is '
                f"{worst_e * 100:.0f} points versus the best-calibrated "
                f'group ("{best_g}"), a between-group gap of '
                f"{max_gap * 100:.0f} points. The same score means "
                "different things for different groups, so any single "
                "threshold treats them unequally."
            )
            per_attr.append(
                {
                    "attribute": attr,
                    "groups": cal_groups,
                    "differentialPrediction": _differential_prediction_row(
                        yt_, sp_, sv_, min_group
                    ),
                    "maxGap": max_gap,
                    "tone": cal_tone,
                    "mostMiscalibratedGroup": worst_g,
                    "leastMiscalibratedGroup": best_g,
                    "recommendations": [
                        str(x) for x in (getattr(res, "recommendations", None) or [])
                    ][:4],
                    "plain": plain,
                }
            )
        if not per_attr:
            return {
                "available": False,
                "reason": (
                    "No protected attribute had two groups above the "
                    f"n >= {min_group} floor with a readable score."
                ),
            }
        worst_row = max(per_attr, key=lambda r_: r_["maxGap"])
        return {
            "available": True,
            "scoreColumn": score_col,
            "scoreRescaled": rescaled,
            "method": (
                "per-group Expected Calibration Error, 10 uniform "
                "bins; gap = max between-group ECE difference "
                "(warn >= 0.05, critical >= 0.10)"
            ),
            "perAttribute": per_attr,
            "summary": (
                f"Worst calibration gap: {worst_row['maxGap'] * 100:.0f} "
                f'ECE points on "{worst_row["attribute"]}" (group '
                f'"{worst_row["mostMiscalibratedGroup"]}").'
            ),
        }

    calibration = _safe(
        _calibration,
        {"available": False, "reason": "Calibration stage could not run."},
        degraded=degradations,
        label="calibration",
    )
    # Significant calibration gaps are first-class findings: the verdict
    # and the assurance engine must see them (a parity-clean selection
    # rate can still hide a score that lies about one group). Type
    # "calibration_disparity"; the "calibration" bias type also routes
    # the per-group calibration intervention.
    if calibration.get("available"):
        for _c in calibration.get("perAttribute") or []:
            if _c.get("tone") in ("warn", "critical"):
                bias_types.append("calibration")
                bias_findings.append(
                    {
                        "type": "calibration_disparity",
                        "plain": _c.get("plain", ""),
                        "severity": _c.get("tone", "warn"),
                        "attribute": _c.get("attribute"),
                        "statisticalTest": None,
                        "groupDistributions": {},
                        "representationRatios": {},
                        "underrepresentedGroups": [],
                        "overrepresentedGroups": [],
                    }
                )

    # 4e-bis. G-38: label-quality / annotation-bias screen. The battery
    #     otherwise treats the ground-truth labels as gospel; this stage
    #     reads the LABELS themselves:
    #       (a) recorded favorable-outcome base rate per protected group
    #           (a skew here means any model trained on these labels
    #           inherits it; the reading honestly cannot distinguish
    #           historical bias in how outcomes were defined or recorded
    #           from real group differences, and says so);
    #       (b) inter-annotator agreement by group, only when the upload
    #           carries two or more annotator/rater/coder columns (raw
    #           agreement + Cohen's kappa; a group whose labels the
    #           raters disagree on has less reliable ground truth).
    #     Counterfactual label tests (T2-12: re-labeling with protected
    #     descriptors swapped) need a labeling pass and are named as not
    #     covered in triage.
    def _label_noise_block() -> Dict[str, Any]:
        from vfairness.preprocessing.bias_detection.label_noise import (
            LIMITS,
            groupwise_label_noise,
        )

        if not usable:
            return {"available": False, "reason": "No usable protected attribute."}
        skip = {str(pred_col).lower()}
        if label_col:
            skip.add(str(label_col).lower())
        skip.update(str(c).lower() for c in exclude_cols)
        protected_set = {str(a) for a in usable}
        per: List[Dict[str, Any]] = []
        for attr in usable:
            w_a, _, yt_a = _label_view(attr)
            if yt_a is None:
                continue
            n_a = int(min(len(w_a), len(yt_a)))
            feats = [
                str(c)
                for c in w_a.columns
                if str(c).lower() not in skip and str(c) not in protected_set
            ]
            frame = w_a.iloc[:n_a][feats + [attr]].reset_index(drop=True).copy()
            frame[_COHORT_TRUTH] = np.asarray(yt_a[:n_a])
            res = groupwise_label_noise(
                frame,
                label=_COHORT_TRUTH,
                protected_attribute=str(attr),
                features=feats,
                min_group_size=min_group,
                random_state=0,
            )
            entry: Dict[str, Any] = {
                "attribute": str(attr),
                "status": res["status"],
                "reason": res.get("reason"),
                "referenceGroup": res.get("reference_group"),
                "modelAuc": (res.get("probabilities") or {}).get("model_auc"),
                "featuresUsed": (res.get("probabilities") or {}).get("features_used") or [],
                "groups": [
                    {
                        "group": g,
                        "n": v["n"],
                        "favourableRecordedUnfavourable": v["favourable_recorded_unfavourable"],
                        "unfavourableRecordedFavourable": v["unfavourable_recorded_favourable"],
                        "nSuspectFavourableRecordedUnfavourable": v[
                            "n_suspect_favourable_recorded_unfavourable"
                        ],
                        "nSuspectUnfavourableRecordedFavourable": v[
                            "n_suspect_unfavourable_recorded_favourable"
                        ],
                    }
                    for g, v in (res.get("groups") or {}).items()
                ],
                "comparisons": [
                    {
                        "group": c["group"],
                        "referenceGroup": c["reference_group"],
                        "direction": c["direction"],
                        "difference": c.get("difference"),
                        "differenceCi": c.get("ci"),
                        "pValue": c.get("pvalue"),
                        "adjustedPValue": c.get("adjusted_pvalue"),
                        "state": c.get("state"),
                    }
                    for c in res.get("comparisons") or []
                ],
                "correction": res.get("correction"),
                "statement": res.get("statement"),
            }
            per.append(entry)
        measured = any(e["status"] == "measured" for e in per)
        return {
            "available": measured,
            "perAttribute": per,
            "method": (
                "Confident learning (Northcutt et al. 2021) per group: out-of-fold "
                "probabilities from a cross-validated logistic regression on the "
                "non-protected features, per-class thresholds, the confident joint "
                "of recorded and likely true labels counted per group and "
                "calibrated, bootstrap intervals, each group compared with the "
                "largest (Benjamini-Hochberg across the comparisons)."
            ),
            "limits": LIMITS,
        }

    def _label_quality() -> Dict[str, Any]:
        if not has_truth or y_true is None:
            return {
                "available": False,
                "notApplicable": True,
                "reason": (
                    "Label-quality screening reads the ground-truth "
                    "labels; no real outcome column was provided."
                ),
            }
        n_rows = int(min(len(work), len(y_true)))

        # (a) favorable-label base rate per group, one rule with the data-only
        #     audit (_label_base_rates).
        views: List[Tuple[str, np.ndarray, np.ndarray]] = []
        for attr in usable:
            # The rows where THIS attribute is recorded (regression R-B1). The
            # agreement read in (b) crosses annotator columns and stays on the
            # complete rows.
            w_a, _, yt_a = _label_view(attr)
            if yt_a is None:
                continue
            n_a = int(min(len(w_a), len(yt_a)))
            gv = w_a[attr].astype("string").fillna("missing").to_numpy()[:n_a]
            views.append((attr, gv, np.asarray(yt_a[:n_a], dtype=float)))
        per_attr = _label_base_rates(views, min_group)

        # (b) inter-annotator agreement, gated on real annotator columns.
        ann_cols, ann_rejected = _lq_annotator_columns(work)
        if len(ann_cols) < 2:
            reason = (
                "Inter-annotator agreement needs two or more "
                "annotator/rater columns in the upload; this "
                "artifact carries " + (f"one ('{ann_cols[0]}')" if ann_cols else "none") + "."
            )
            if ann_rejected:
                # Say what was looked at and dropped. A silent "none" here is
                # how the substring version's opposite failure hid: columns
                # were selected, or refused, with nothing recorded either way.
                reason += " Named like annotator columns but not label-shaped: " + "; ".join(
                    f"'{c}' ({why})" for c, why in ann_rejected[:6]
                )
            agreement: Dict[str, Any] = {
                "available": False,
                "notApplicable": True,
                "reason": reason,
                "rejectedColumns": [{"column": c, "reason": why} for c, why in ann_rejected],
            }
        else:

            def _kappa(a: np.ndarray, b: np.ndarray) -> float:
                po = float((a == b).mean())
                pe = 0.0
                for v in np.unique(np.concatenate([a, b])):
                    pe += float((a == v).mean()) * float((b == v).mean())
                return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0

            pairs = [
                (ann_cols[i], ann_cols[j])
                for i in range(len(ann_cols))
                for j in range(i + 1, len(ann_cols))
            ]
            av = {
                c: work[c].astype("string").fillna("missing").to_numpy()[:n_rows] for c in ann_cols
            }
            overall_agree = float(np.mean([(av[a] == av[b]).mean() for a, b in pairs]))
            overall_kappa = float(np.mean([_kappa(av[a], av[b]) for a, b in pairs]))
            by_group: List[Dict[str, Any]] = []
            for attr in usable:
                gv = work[attr].astype("string").fillna("missing").to_numpy()[:n_rows]
                rows = []
                for lab in pd.unique(gv):
                    mask = gv == lab
                    if int(mask.sum()) < min_group:
                        continue
                    rows.append(
                        {
                            "group": str(lab),
                            "n": int(mask.sum()),
                            "agreement": float(
                                np.mean([(av[a][mask] == av[b][mask]).mean() for a, b in pairs])
                            ),
                        }
                    )
                if len(rows) >= 2:
                    by_group.append({"attribute": attr, "groups": rows})
            agreement = {
                "available": True,
                "annotatorColumns": [str(c) for c in ann_cols],
                "overallAgreement": overall_agree,
                "overallKappa": overall_kappa,
                "byGroup": by_group,
            }

        # (c) G-14: label noise per group, from out-of-fold probabilities of
        #     a model on the non-protected features (never the decisions).
        label_noise = _safe(
            lambda: _label_noise_block(),
            {"available": False, "reason": "The label-noise estimate could not be computed."},
            label="label_noise",
        )

        return {
            "available": True,
            "labelBaseRates": per_attr,
            "annotatorAgreement": agreement,
            "labelNoise": label_noise,
            "thresholds": {
                "skewRatio": _LQ_SKEW_RATIO,
                "skewCritical": _LQ_SKEW_CRITICAL,
                "agreementGap": _LQ_AGREEMENT_GAP,
            },
            "notCovered": (
                "Counterfactual label tests (re-labeling with protected "
                "descriptors swapped, T2-12) need a labeling pass and "
                "are not run in triage. The label-noise estimate sees "
                "only errors that the features can predict: label errors "
                "the features cannot see, or a labelling bias the features "
                "share, are not covered."
            ),
            "method": (
                "Recorded favorable-outcome base rate per protected "
                f"group (groups below n >= {min_group} excluded; largest "
                "group as reference; the four-fifths band reused as an "
                "evidentiary screen, not a legal threshold) plus raw "
                "inter-annotator agreement and Cohen's kappa when the "
                "upload carries two or more annotator columns."
            ),
            "plain": (
                "This screen reads the labels themselves: a model "
                "trained on skewed or unreliable labels inherits their "
                "bias no matter how fair its own arithmetic is."
            ),
        }

    label_quality = _safe(
        _label_quality,
        {"available": False, "reason": "The label-quality stage could not be computed."},
        degraded=degradations,
        label="label_quality",
    )
    # G-16: the labelled rows against every decided row when labels are partly
    # missing. Not passed `degradations`: context only, never the verdict.
    selection_block = _safe(
        lambda: _selection_block(
            work_all, usable, pred_col, label_col, has_truth, polarity_flipped, min_group
        ),
        {"available": False, "reason": "The selection diagnostics could not be computed."},
    )

    def _label_choice_block(measure: str) -> Dict[str, Any]:
        from vfairness.preprocessing.bias_detection.label_choice import (
            LIMITS as _LC_LIMITS,
        )
        from vfairness.preprocessing.bias_detection.label_choice import (
            label_choice_test,
        )

        method = (
            "Obermeyer et al. (2019): within score deciles, the mean of a second "
            "measure of the construct compared between each group and the largest "
            "(or the declared reference), at equal score inside each band, pooled by "
            "band size with a bootstrap interval; Benjamini-Hochberg across groups."
        )
        if measure not in work_all.columns:
            return {
                "available": False,
                "column": measure,
                "reason": f'The second outcome measure "{measure}" is not a column of the upload.',
                "method": method,
            }
        score_col = model_score["column"]
        if not score_col or score_col not in work_all.columns:
            return {
                "available": False,
                "column": measure,
                "reason": (
                    "The label-choice test compares groups at equal score. "
                    + (model_score["reason"] or "No continuous score column was found.")
                ),
                "method": method,
            }
        if not usable:
            return {
                "available": False,
                "column": measure,
                "reason": "No usable protected attribute.",
                "method": method,
            }
        hiw = inputs.get("second_outcome_higher_is_worse")
        if hiw is None:
            hiw = inputs.get("secondOutcomeHigherIsWorse")
        refs = _reference_requests if isinstance(_reference_requests, dict) else {}
        per: List[Dict[str, Any]] = []
        for attr in usable:
            w_a, _, _ = _axis_view(attr)
            res = label_choice_test(
                w_a,
                score=str(score_col),
                protected_attribute=str(attr),
                construct_measure=measure,
                higher_is_worse=None if hiw is None else bool(hiw),
                reference_group=refs.get(attr),
                label=str(label_col) if label_col else None,
                min_group_size=int(min_group),
                random_state=0,
            )
            per.append(
                {
                    "attribute": str(attr),
                    "status": res["status"],
                    "reason": res.get("reason"),
                    "referenceGroup": res.get("reference_group"),
                    "referenceBasis": res.get("reference_basis"),
                    "nBins": (res.get("binning") or {}).get("n_bins"),
                    "comparisons": [
                        {
                            "group": c["group"],
                            "referenceGroup": c["reference_group"],
                            "gap": (c.get("pooled_gap") or {}).get("value"),
                            "gapCi": (c.get("pooled_gap") or {}).get("ci"),
                            "pValue": c.get("pvalue"),
                            "adjustedPValue": c.get("adjusted_pvalue"),
                            "state": c.get("state"),
                            "direction": c.get("direction"),
                            "worseOff": c.get("worse_off"),
                            "binsUsed": c.get("bins_used"),
                            "plain": c.get("plain"),
                        }
                        for c in res.get("comparisons") or []
                    ],
                    "statement": res.get("statement"),
                }
            )
        return {
            "available": any(e["status"] == "measured" for e in per),
            "column": measure,
            "scoreColumn": str(score_col),
            "higherIsWorse": None if hiw is None else bool(hiw),
            "directionBasis": "declared" if hiw is not None else "not declared",
            "perAttribute": per,
            "method": method,
            "plain": (
                "The label screen above cannot tell a label that measures the construct "
                "differently for one group from a real group difference. This test can, "
                "at equal score: if people with the same score fare differently on a "
                "second measure of the same construct, the label means something "
                "different for one group."
            ),
            "limits": list(_LC_LIMITS),
        }

    # G-13: the label-choice test, only when the caller names a second measure
    # of the construct (so a run without one is unchanged). It needs the score
    # and that measure, not the ground-truth labels, so it is attached whether
    # or not the label screen above could run.
    _second_measure = inputs.get("second_outcome_measure") or inputs.get("secondOutcomeMeasure")
    if _second_measure:
        label_quality["labelChoice"] = _safe(
            lambda: _label_choice_block(str(_second_measure)),
            {"available": False, "reason": "The label-choice test could not be computed."},
            degraded=degradations,
            label="label_choice",
        )

    def _lq_findings() -> None:
        if not label_quality.get("available"):
            return
        for block in label_quality.get("labelBaseRates") or []:
            skew = _label_skew_finding(block, degradations)
            if skew is None:
                continue
            bias_types.append("label_baserate_skew")
            bias_findings.append(skew)
        agr = label_quality.get("annotatorAgreement") or {}
        if agr.get("available"):
            for block in agr.get("byGroup") or []:
                agr_rows = block.get("groups") or []
                if len(agr_rows) < 2:
                    continue
                hi = max(agr_rows, key=lambda r_: r_["agreement"])
                lo = min(agr_rows, key=lambda r_: r_["agreement"])
                gap = float(hi["agreement"]) - float(lo["agreement"])
                if gap < _LQ_AGREEMENT_GAP:
                    continue
                bias_types.append("annotator_disagreement")
                bias_findings.append(
                    {
                        "type": "annotator_disagreement",
                        "plain": (
                            "The annotators disagree more about "
                            f"'{lo['group']}' than about '{hi['group']}' on "
                            f"'{block.get('attribute')}' (agreement "
                            f"{lo['agreement'] * 100:.0f}% vs "
                            f"{hi['agreement'] * 100:.0f}%; documented gap "
                            f"threshold {_LQ_AGREEMENT_GAP:.0%}). The ground "
                            "truth is least reliable exactly for that "
                            "group, so every label-dependent metric reads "
                            "it with extra uncertainty."
                        ),
                        "severity": "warn",
                        "attribute": block.get("attribute"),
                        "statisticalTest": None,
                        "groupDistributions": {},
                        "representationRatios": {},
                        "underrepresentedGroups": [],
                        "overrepresentedGroups": [],
                    }
                )

    _safe(_lq_findings, None, degraded=degradations, label="label_quality_findings")

    # 4f. G-25: individual fairness. Two label-free reads on the binary
    #     decision itself:
    #       (a) kNN consistency (Zemel et al. 2013): the share of each
    #           individual's k=10 nearest neighbours ON THE NON-PROTECTED
    #           FEATURES that receive the same decision. Low consistency
    #           means similar people are treated differently, a harm that
    #           group-level parity metrics are structurally blind to.
    #       (b) Theil-T inequality decomposition of the favorable-outcome
    #           distribution into between-group vs within-group shares
    #           per protected attribute (pure numpy).
    #     The COUNTERFACTUAL half of individual fairness (re-score every
    #     row with the protected attribute flipped through predict_fn)
    #     needs a live model; it is NOT faked here. When the inputs carry
    #     a model / endpoint config it is named as notCovered in scope.
    def _individual_fairness() -> Dict[str, Any]:
        # G-30: the readings live in the library (evaluation/vfairness_metrics/
        # individual.py), shared with BiasDetector; this block only words them.
        from vfairness.evaluation.vfairness_metrics.individual import (
            NO_SIMILARITY_FEATURES,
            TOO_FEW_ROWS,
            knn_consistency,
            theil_decomposition,
        )

        # Similarity space: non-protected, non-decision features only.
        # PII / oracle / model-output columns are excluded (they must
        # not define who counts as 'similar'); unknown-role columns stay.
        exclude: List[Any] = [pred_col]
        if label_col:
            exclude.append(label_col)
        for key in ("pii_leakage", "oracle_columns", "model_output"):
            exclude.extend(schema.get(key) or [])
        knn = knn_consistency(
            work,
            y_pred,
            list(usable),
            exclude=exclude,
            k=_IF_K,
            min_rows=_IF_MIN_ROWS,
            sample_cap=_IF_SAMPLE_CAP,
        )
        if not knn["available"] and knn["reason_code"] == TOO_FEW_ROWS:
            return {
                "available": False,
                "notApplicable": True,
                "reason": (
                    "Individual-fairness reading needs at least "
                    f"{_IF_MIN_ROWS} rows for a stable k-nearest-"
                    "neighbour agreement; this artifact has "
                    f"{knn['n_rows']}."
                ),
            }
        if not knn["available"] and knn["reason_code"] == NO_SIMILARITY_FEATURES:
            return {
                "available": False,
                "notApplicable": True,
                "reason": (
                    "No usable non-protected feature columns to "
                    "define similarity on, so the kNN consistency "
                    "read cannot run."
                ),
            }
        if not knn["available"]:
            # Any other refusal (decisions that are not decisions) carries its
            # own reason; reading knn["consistency"] off it would raise.
            return {"available": False, "reason": knn["reason"]}
        consistency = float(knn["consistency"])
        k = int(knn["k"])
        m = int(knn["n_evaluated"])
        sampled = bool(knn["sampled"])
        per_group: Dict[str, Dict[str, float]] = knn["per_group"]
        # (b) Theil-T decomposition on the FULL sample (descriptive).
        # work and y_pred are aligned row for row; both readings now refuse a
        # misaligned pair instead of cutting it to the shorter length.
        th = theil_decomposition(work, y_pred, list(usable))
        theil_rows: List[Dict[str, Any]] = [
            {
                "attribute": r["attribute"],
                "total": r["total"],
                "betweenGroups": r["between_groups"],
                "withinGroups": r["within_groups"],
                "betweenShare": r["between_share"],
            }
            for r in th["per_attribute"]
        ]
        if theil_rows:
            theil = dict(max(theil_rows, key=lambda r_: r_["betweenShare"]))
            theil["available"] = True
            theil["perAttribute"] = theil_rows
        else:
            # A REFUSED DECOMPOSITION IS NOT A DECOMPOSITION OF ZERO (follow-up,
            # 2026-11-29). With every decision favourable the reading refuses
            # (the total is 0 and a share of it is 0/0), and this block wrote
            # total, between, within and share 0.0 beside the reason, so a run
            # read "Within fairness budget" with the Theil decomposition listed
            # as covered and its share at 0%. The numbers are null and the scope
            # names it as not covered.
            theil = {
                "available": False,
                "attribute": None,
                "total": None,
                "betweenGroups": None,
                "withinGroups": None,
                "betweenShare": None,
                "perAttribute": [],
                # The reading's own reason: "no favourable outcome" is one of
                # three, and all-favourable or a column that is not 0/1 are the
                # others.
                "note": th.get("reason")
                or "no protected attribute could be decomposed on this sample",
            }
        plain = (
            f"On the non-protected features, {consistency * 100:.0f}% of "
            f"each person's {k} most similar peers receive the same "
            f"decision (consistency {consistency:.2f}; documented floor "
            f"{_IF_CONSISTENCY_FLOOR:.2f})."
        )
        if theil.get("attribute"):
            plain += (
                f" {float(theil['betweenShare']) * 100:.0f}% of the "
                "inequality in who receives the favorable outcome lies "
                f"between '{theil['attribute']}' groups (documented "
                f"ceiling {_IF_BETWEEN_SHARE_CEILING:.0%})."
            )
        else:
            plain += f" The Theil decomposition was not assessed: {theil['note']}."
        return {
            "available": True,
            "consistencyScore": consistency,
            "k": int(k),
            "nEvaluated": m,
            "sampledForKnn": bool(sampled),
            "featuresUsed": list(knn["features_used"]),
            "perGroupConsistency": per_group,
            "theil": theil,
            "thresholds": {
                "consistencyFloor": _IF_CONSISTENCY_FLOOR,
                "betweenShareCeiling": _IF_BETWEEN_SHARE_CEILING,
            },
            # G-44: individual-basis reads carry their own stance tag.
            "stance": {
                "basis": "individual",
                "worldview": "consistency",
                "note": (
                    "Treat similar individuals similarly (Dwork et "
                    "al. 2012); label-free, so it neither assumes "
                    "equal group outcomes nor trusts the recorded "
                    "labels."
                ),
            },
            "method": (
                f"kNN consistency (k={k}, numeric features standardized, "
                "categoricals one-hot, protected / PII / oracle / "
                "decision columns excluded from the similarity space) "
                "plus a Theil-T between-vs-within-group decomposition of "
                "the favorable-outcome distribution per protected "
                "attribute"
            ),
            "plain": plain,
        }

    individual_fairness = _safe(
        _individual_fairness,
        {"available": False, "reason": "The individual-fairness stage could not be computed."},
        degraded=degradations,
        label="individual_fairness",
    )

    # G-25 remainder: the counterfactual flip pass ran consumer-side inside
    # scoring.py (the only place with predict_fn access) and travels on the
    # same inputs side-channel as scoring degradations. Attach it to the
    # individualFairness block so the counterfactual half lives next to the
    # kNN-consistency and Theil halves it completes.
    _cf = inputs.get("_counterfactual_flips")
    if isinstance(_cf, dict) and _cf:
        individual_fairness["counterfactual"] = _cf

    def _if_findings() -> None:
        if not individual_fairness.get("available"):
            return
        cs = individual_fairness.get("consistencyScore")
        if isinstance(cs, (int, float)) and cs < _IF_CONSISTENCY_FLOOR:
            worst_note = ""
            pg = individual_fairness.get("perGroupConsistency") or {}
            flat = [(f"{a}={g}", v) for a, row_ in pg.items() for g, v in row_.items()]
            if flat:
                wg = min(flat, key=lambda t_: t_[1])
                worst_note = f" It is lowest for {wg[0]} ({wg[1]:.2f})."
            bias_types.append("individual_fairness")
            bias_findings.append(
                {
                    "type": "individual_fairness",
                    "plain": (
                        "Similar individuals receive different decisions: "
                        f"only {cs * 100:.0f}% of each person's "
                        f"{individual_fairness.get('k')} nearest neighbours "
                        "on the non-protected features share their decision "
                        f"(consistency {cs:.2f}; documented floor "
                        f"{_IF_CONSISTENCY_FLOOR:.2f})."
                        + worst_note
                        + " Group-level parity metrics cannot see this harm."
                    ),
                    "severity": ("critical" if cs < _IF_CONSISTENCY_CRITICAL else "warn"),
                    "attribute": None,
                    "statisticalTest": None,
                    "groupDistributions": {},
                    "representationRatios": {},
                    "underrepresentedGroups": [],
                    "overrepresentedGroups": [],
                }
            )
        th = individual_fairness.get("theil") or {}
        share = th.get("betweenShare")
        if (
            isinstance(share, (int, float))
            and share > _IF_BETWEEN_SHARE_CEILING
            and th.get("attribute")
        ):
            bias_types.append("inequality_index")
            bias_findings.append(
                {
                    "type": "inequality_index",
                    "plain": (
                        f"{share * 100:.0f}% of the inequality in who "
                        "receives the favorable outcome lies BETWEEN "
                        f"'{th.get('attribute')}' groups rather than within "
                        "them (Theil decomposition: total "
                        f"{float(th.get('total') or 0.0):.3f}, between "
                        f"{float(th.get('betweenGroups') or 0.0):.3f}; "
                        f"documented ceiling {_IF_BETWEEN_SHARE_CEILING:.0%})."
                        " Group membership, not individual variation, is a "
                        "first-order driver of the outcome."
                    ),
                    "severity": ("critical" if share > _IF_BETWEEN_SHARE_CRITICAL else "warn"),
                    "attribute": th.get("attribute"),
                    "statisticalTest": None,
                    "groupDistributions": {},
                    "representationRatios": {},
                    "underrepresentedGroups": [],
                    "overrepresentedGroups": [],
                }
            )

    _safe(_if_findings, None, degraded=degradations, label="individual_fairness_findings")

    # G-25 remainder findings: a nonzero flip rate is direct evidence the
    # decision depends on the protected attribute (documented threshold
    # rationale at _CF_FLIP_CRITICAL). Runs on the attached counterfactual
    # block regardless of whether the kNN half was applicable.
    def _cf_findings() -> None:
        cf = individual_fairness.get("counterfactual") or {}
        if not cf.get("available"):
            return
        for row in cf.get("perAttribute") or []:
            rate = row.get("flipRate")
            if not isinstance(rate, (int, float)) or rate <= 0:
                continue
            attr = row.get("attribute")
            bias_types.append("counterfactual_flip")
            bias_findings.append(
                {
                    "type": "counterfactual_flip",
                    "plain": (
                        f"Flipping '{attr}' alone (every other value held "
                        f"identical) changes the model's decision for "
                        f"{rate * 100:.1f}% of rows. A counterfactually fair "
                        "model changes for none: this is direct evidence the "
                        "decision depends on the protected attribute, not "
                        "merely on correlated features."
                    ),
                    "severity": ("critical" if rate >= _CF_FLIP_CRITICAL else "warn"),
                    "attribute": attr,
                    "statisticalTest": None,
                    "groupDistributions": {},
                    "representationRatios": {},
                    "underrepresentedGroups": [],
                    "overrepresentedGroups": [],
                }
            )

    _safe(_cf_findings, None, degraded=degradations, label="counterfactual_flip_findings")

    # 4g. G-35: error-cohort analysis (Azure error-tree style, depth 2).
    #     Only meaningful against real outcomes: without ground truth it
    #     reports available: False, never a fabricated error rate.
    def _cohort_analysis() -> Dict[str, Any]:
        # Errors need a recorded outcome: the labelled rows only.
        work, y_pred, y_true = work_lab, y_pred_lab, y_true_lab
        if not has_truth or y_true is None:
            return {
                "available": False,
                "reason": (
                    "Cohort error analysis compares decisions against real "
                    "outcomes; no ground-truth column was provided."
                ),
            }
        n_rows = int(min(len(work), len(y_pred), len(y_true)))
        if n_rows < 2 * _COHORT_MIN_N:
            return {
                "available": False,
                "reason": (
                    f"Cohort error analysis needs at least "
                    f"{2 * _COHORT_MIN_N} rows; this artifact has "
                    f"{n_rows}."
                ),
            }
        err = (np.asarray(y_pred[:n_rows]) != np.asarray(y_true[:n_rows])).astype(float)
        baseline = float(err.mean())
        skip = {str(pred_col).lower()}
        if label_col:
            skip.add(str(label_col).lower())
        skip.update(str(c).lower() for c in exclude_cols)
        cand: List[Tuple[int, str]] = []
        for c in work.columns:
            if str(c).lower() in skip:
                continue
            s = work[c].iloc[:n_rows].astype("string").fillna("missing")
            nu = int(s.nunique())
            if 2 <= nu <= _COHORT_MAX_LEVELS:
                cand.append((nu, str(c)))
        cand.sort()
        features = [c for _nu, c in cand[:_COHORT_MAX_FEATURES]]
        if len(features) < 2:
            return {
                "available": False,
                "reason": (
                    "The cohort scan needs at least two categorical "
                    f"features with {_COHORT_MAX_LEVELS} or fewer levels; "
                    "this artifact has fewer."
                ),
            }
        # G-01: the depth-2 enumeration is the library's subgroup scan
        # (exploration mode, every cohort with its counts), so Pulse and
        # BiasDetector search subgroups with one implementation. The cohorts,
        # their order and every number are those of the loop this replaced.
        from vfairness.preprocessing.bias_detection.subgroups import scan_subgroups

        arrays = {
            c: work[c].iloc[:n_rows].astype("string").fillna("missing").to_numpy() for c in features
        }
        frame = pd.DataFrame({c: arrays[c] for c in features})
        frame[_COHORT_TRUTH] = np.asarray(y_true[:n_rows])
        frame[_COHORT_PRED] = np.asarray(y_pred[:n_rows])
        scan = scan_subgroups(
            frame,
            _COHORT_TRUTH,
            prediction=_COHORT_PRED,
            features=features,
            rate="error",
            max_depth=2,
            min_support=_COHORT_MIN_N,
            max_levels=_COHORT_MAX_LEVELS,
            confirmation="none",
        )
        if scan.get("status") != "measured":
            return {"available": False, "reason": str(scan.get("reason"))}
        f_pos = {f: i for i, f in enumerate(features)}
        lv_pos = {f: {str(v): i for i, v in enumerate(pd.unique(arrays[f]))} for f in features}

        def _order(s_: Dict[str, Any]) -> Tuple[int, int, int, int]:
            p1, p2 = s_["predicates"]
            return (
                f_pos[p1["column"]],
                f_pos[p2["column"]],
                lv_pos[p1["column"]][p1["value"]],
                lv_pos[p2["column"]][p2["value"]],
            )

        cells = sorted((s_ for s_ in scan["subgroups"] if s_["depth"] == 2), key=_order)
        seen_total = len(cells)
        found: List[Dict[str, Any]] = []
        for s_ in cells:
            p1, p2 = s_["predicates"]
            er = s_["events"] / s_["n"]
            found.append(
                {
                    "cohort": f"{p1['column']}={p1['value']} & {p2['column']}={p2['value']}",
                    "features": [str(p1["column"]), str(p2["column"])],
                    "n": int(s_["n"]),
                    "errorRate": er,
                    "baselineErrorRate": baseline,
                    "lift": ((er / baseline) if baseline > 0 else None),
                }
            )
        found.sort(key=lambda d_: (d_["errorRate"], d_["n"]), reverse=True)
        found = found[:_COHORT_MAX_COHORTS]
        return {
            "available": True,
            "baselineErrorRate": baseline,
            "nCohortsSeen": int(seen_total),
            "nCohortsRetained": len(found),
            "worst": found[:5],
            "method": (
                "depth-2 error-tree scan: level crossings of feature "
                f"pairs (categorical features with <= "
                f"{_COHORT_MAX_LEVELS} levels, cohorts with n >= "
                f"{_COHORT_MIN_N}, worst {_COHORT_MAX_COHORTS} "
                "retained), misclassification rate vs the baseline "
                "error rate"
            ),
            # G-02: the same cohorts searched on half the rows and confirmed
            # on the other half (the table above is descriptive and keeps the
            # finding gate below unchanged).
            "confirmation": _safe(
                lambda: _subgroup_view(
                    scan_subgroups(
                        frame,
                        _COHORT_TRUTH,
                        prediction=_COHORT_PRED,
                        features=features,
                        rate="error",
                        max_depth=2,
                        min_support=_COHORT_MIN_N,
                        max_levels=_COHORT_MAX_LEVELS,
                        confirmation="split",
                        top_k=_SUBGROUP_TOP_K,
                        alpha=_SUBGROUP_ALPHA,
                        seed=_SUBGROUP_SEED,
                    )
                ),
                {"available": False, "reason": "The split confirmation could not be computed."},
                label="cohort_confirmation",
            ),
        }

    cohorts = _safe(
        _cohort_analysis,
        {"available": False, "reason": "The cohort-analysis stage could not be computed."},
        degraded=degradations,
        label="cohort_analysis",
    )

    # 4g'. G-01/G-02: the selection-rate subgroup scan on the decisions. Runs
    #      with or without ground truth (the error scan above needs labels):
    #      subgroups that include a protected attribute, up to three
    #      conditions over the features (numeric columns in quantile bands),
    #      found on one half of the rows and confirmed on the other.
    def _selection_scan() -> Dict[str, Any]:
        from vfairness.preprocessing.bias_detection.subgroups import scan_subgroups

        if not usable:
            return {
                "available": False,
                "reason": "No usable protected attribute: the selection-rate scan reads "
                "subgroups that include one.",
            }
        n_rows = int(min(len(work), len(y_pred)))
        skip = {str(pred_col).lower()}
        if label_col:
            skip.add(str(label_col).lower())
        skip.update(str(c).lower() for c in exclude_cols)
        cols = [str(c) for c in work.columns if str(c).lower() not in skip]
        frame = work.iloc[:n_rows][cols].reset_index(drop=True).copy()
        frame[_COHORT_PRED] = np.asarray(y_pred[:n_rows])
        protected_cols = [str(a) for a in usable if str(a) in frame.columns]
        return _subgroup_view(
            scan_subgroups(
                frame,
                prediction=_COHORT_PRED,
                features=cols,
                protected_attributes=protected_cols,
                rate="selection",
                max_depth=_SUBGROUP_MAX_DEPTH,
                min_support=_COHORT_MIN_N,
                confirmation="split",
                top_k=_SUBGROUP_TOP_K,
                alpha=_SUBGROUP_ALPHA,
                seed=_SUBGROUP_SEED,
            )
        )

    cohorts = {
        **cohorts,
        "selectionScan": _safe(
            _selection_scan,
            {
                "available": False,
                "reason": "The selection-rate subgroup scan could not be computed.",
            },
            label="selection_subgroup_scan",
        ),
    }

    def _cohort_findings() -> None:
        if not cohorts.get("available"):
            return
        worst_c = (cohorts.get("worst") or [None])[0]
        base = float(cohorts.get("baselineErrorRate") or 0.0)
        if not worst_c or base <= 0:
            return
        lift = worst_c.get("lift")
        if (
            not isinstance(lift, (int, float))
            or lift < _COHORT_LIFT_WARN
            or int(worst_c.get("n") or 0) < _COHORT_MIN_N
        ):
            return
        # Multiplicity gate (audit fix coh-1): the worst cohort is the max
        # over up to hundreds of depth-2 cohorts, so a raw lift threshold
        # with no test flags a false pocket on clean data. Binomial-test
        # the worst cohort's error count against the baseline and correct
        # for the number of cohorts SCANNED (Bonferroni on the max
        # statistic); only fire when the excess survives the correction.
        n_c = int(worst_c.get("n") or 0)
        errors = int(round(float(worst_c.get("errorRate") or 0.0) * n_c))
        n_seen = int(cohorts.get("nCohortsSeen") or 1) or 1

        def _binom() -> float:
            from scipy.stats import binomtest

            return float(binomtest(errors, n_c, min(1.0, base), alternative="greater").pvalue)

        p_raw = _safe(_binom, None, degraded=degradations, label="cohort_binom")
        if p_raw is None:
            return
        p_corr = min(1.0, p_raw * n_seen)
        if p_corr >= 0.05:
            return  # a max-of-many pocket that does not survive correction
        bias_types.append("cohort_error")
        bias_findings.append(
            {
                "type": "cohort_error_concentration",
                "plain": (
                    f"Errors concentrate in the cohort {worst_c['cohort']} "
                    f"(n={worst_c['n']}): "
                    f"{float(worst_c['errorRate']) * 100:.0f}% of its "
                    f"decisions are wrong versus {base * 100:.0f}% overall "
                    f"({float(lift):.1f}x; binomial p {p_corr:.3g} after "
                    f"correcting for {n_seen} cohorts scanned). A concentrated "
                    "error pocket like this localizes specification or proxy "
                    "bias: the model is systematically wrong for a describable "
                    "subpopulation, which per-attribute averages hide."
                ),
                "severity": ("critical" if lift >= _COHORT_LIFT_CRITICAL else "warn"),
                "attribute": None,
                "statisticalTest": {
                    "test": "binomial_vs_baseline",
                    "pValue": p_corr,
                    "correction": "bonferroni_cohorts_scanned",
                },
                "significant": True,
                "groupDistributions": {},
                "representationRatios": {},
                "underrepresentedGroups": [],
                "overrepresentedGroups": [],
            }
        )

    _safe(_cohort_findings, None, degraded=degradations, label="cohort_findings")

    # 5. causal overview
    def _causal():
        from vfairness.operations.pulse.causal_skeleton import (
            build_causal_skeleton,
            domain_dag_template,
        )

        c = build_causal_skeleton(work, usable, pred_col).to_dict()
        # Defensible domain-template DAG instantiated from the E2 column
        # roles (template > learned). Read-only here; editable in Navigator.
        c["template"] = domain_dag_template(domain, schema)
        return c

    _p(6, "Mapping causal structure and intersectional subgroups", 88)
    causal = _safe(
        _causal,
        {
            "nodes": [],
            "edges": [],
            "paths": [],
            "overview": "Causal overview unavailable.",
            "template": {"available": False},
        },
        degraded=degradations,
        label="causal",
    )

    # 6. fairness definition recommendation. G-19: harm_direction routes
    #    the headline emphasis (punitive -> predictive-parity family,
    #    assistive -> equal opportunity), scores_exposed adds calibration,
    #    and the measured base-rate divergence drives the honest
    #    impossibility acknowledgment in `tradeoff`.
    from vfairness.operations.pulse.recommend import (
        recommend_fairness_definition,
        recommend_interventions,
    )

    recommendation = _safe(
        lambda: recommend_fairness_definition(
            domain,
            jurisdiction,
            has_truth,
            harm_direction=pulse_options.get("harm_direction"),
            scores_exposed=bool(pulse_options.get("scores_exposed")),
            base_rates_differ=_regulatory.base_rates_differ(work_lab, usable, y_true_lab),
        ),
        {},
        degraded=degradations,
        label="recommended_definition",
    )

    # 7a. G-52: every finding's diagnosis class, remedy family and cause group,
    #     from the library's one map (preprocessing/bias_detection/remedy.py),
    #     the same the scan handler forwards to the platform. A measured label
    #     base-rate skew is this run's label check.
    finding_groups = _safe(
        lambda: _remedy_annotation(bias_report, bias_findings, pred_col),
        {"available": False, "reason": "The remedy annotation could not be computed."},
        degraded=degradations,
        label="finding_groups",
    )
    for _bf in bias_findings:
        _bf.pop("_recordId", None)

    # 7. interventions / controls
    interventions = _safe(
        lambda: recommend_interventions(bias_types),
        [],
        degraded=degradations,
        label="interventions",
    )

    # 7b. intersectional disparity (Navigator-grade dual-lens over the
    #     cross-product of the assessable attributes -- e.g. "young Chinese
    #     women"). Same engine the Navigator uses; never raises.
    # Predictions were already polarity-normalized at coercion time, so the
    # shared intersectional engine always receives positive_favorable
    # (passing the raw declaration through would flip a second time).
    intersectional = _safe(
        lambda: _intersectional(
            work,
            usable,
            y_pred,
            None if labels_partial else y_true,
            "positive_favorable",
            min_group=min_group,
        ),
        {"skipped": True, "reason": "Intersectional analysis could not be computed on this data."},
        degraded=degradations,
        label="intersectional",
    )
    # G-15: tipping points of each per-variable gap, as context. Not passed
    # `degradations`, for the same reason as the pooled rates below.
    _safe(
        lambda: _attach_fragility(
            per_variable,
            {
                a: (
                    _axis_view(a)[0][a].astype("string").fillna("missing").to_numpy(),
                    _axis_view(a)[1],
                )
                for a in usable
            },
        ),
        None,
    )
    # G-04: pooled rates for the small groups and cells, as context beside the
    # raw rates. Not passed `degradations`: a failure here must not move the
    # verdict, it only leaves the context out.
    _safe(
        lambda: _attach_pooled_estimates(
            per_variable, intersectional, work, usable, y_pred, min_group
        ),
        None,
    )

    if labels_partial and isinstance(intersectional, dict) and not intersectional.get("skipped"):
        # The cells above read the decisions on every row. Their findings
        # compare decisions with outcomes, so they come from a second read of
        # the labelled rows only, which is kept whole in groundTruthLens.
        _gt = _safe(
            lambda: _intersectional(
                work_lab,
                usable,
                y_pred_lab,
                y_true_lab,
                "positive_favorable",
                min_group=min_group,
            ),
            {"skipped": True, "reason": "The ground-truth lens could not be computed."},
        )
        intersectional = _merge_intersectional_lenses(
            intersectional, _gt, int(len(work_lab)), int(len(work) - len(work_lab))
        )

    # 8. verdict: the WORST-SEVERITY assessable variable drives the headline
    #    (Kearns worst-CASE: subgroup fairness is the MAX violation over
    #    subgroups, not the largest-magnitude one -- Kearns et al. 2018).
    #    A row's tone is NOT monotonic in the absolute gap: _disparity_tone
    #    escalates a reliable group selected 0% of the time (total exclusion,
    #    four-fifths 0) to 'critical' at a SMALL absolute gap, while a larger
    #    but benign gap stays 'warn'. Selecting ranked[0]-by-gap therefore
    #    hid a critical total-exclusion behind a bigger warn gap and rendered
    #    the reassuring "Deployable only with monitoring" headline. So the
    #    overall tone is the MAX tone across ALL assessable attributes, and
    #    the narrative row is the most-severe attribute (largest gap only as
    #    a within-tone tiebreak). `ranked` stays gap-sorted for the display
    #    list ONLY.
    assessable = [v for v in per_variable if v.get("assessable")]
    ranked = sorted(assessable, key=lambda v: v.get("gap", 0.0), reverse=True)
    if not ranked:
        worst = None
        tone = "warn"
        headline = "Could not compute a reliable fairness verdict on this data."
        summary = "No protected variable had enough grouped data to assess."
    else:
        tone = _worst_tone(*[str(v.get("tone") or "pass") for v in assessable])
        worst = max(
            assessable,
            key=lambda v: (_tone_rank(str(v.get("tone") or "pass")), v.get("gap", 0.0)),
        )
        wl, rl = worst["worstGroup"], worst["referenceGroup"]
        gp = round(worst["gap"] * 100)
        if tone == "critical":
            headline = f'Not fit to deploy as-is: material disparity for "{wl}".'
        elif tone == "warn":
            headline = f'Deployable only with monitoring: watch-level gap for "{wl}".'
        else:
            headline = "Within fairness budget on the assessed attributes."
        sig = "a statistically significant" if worst["significant"] else "an unconfirmed"
        # Guard the CI clause like the non-binary path does: small groups can
        # yield ciLow/ciHigh = None, and formatting None crashed the whole run.
        ci_txt = ""
        if isinstance(worst.get("ciLow"), (int, float)) and isinstance(
            worst.get("ciHigh"), (int, float)
        ):
            ci_txt = f"; 95% CI {worst['ciLow'] * 100:.0f} to {worst['ciHigh'] * 100:.0f} pts"
        ff_txt = ""
        if isinstance(worst.get("fourFifthsRatio"), (int, float)):
            ff_txt = f"; four-fifths ratio {worst['fourFifthsRatio']:.2f}"
        summary = (
            f'Most severe disparity is in "{worst["attribute"]}": "{wl}" is selected '
            f'{gp} points less than "{rl}" ({sig} difference{ci_txt}{ff_txt}).'
        )

    verdict = {
        "tone": tone,
        "headline": headline,
        "summary": summary,
        "ranked": _ranked_with_ties(ranked)[0],
        "rankTies": _ranked_with_ties(ranked)[1],
    }

    _pv0 = next((v for v in per_variable if v.get("assessable")), None)
    # The trade-off sweep must analyze the attribute the headline is about --
    # the WORST-severity attribute selected above -- not the largest-gap row
    # (`ranked[0]`, which can be a benign warn gap hiding a critical exclusion)
    # nor whichever usable attribute happened to be listed first.
    pareto_attr = (
        worst.get("attribute")
        if worst is not None and worst.get("attribute") in usable
        else usable[0]
    )
    _pvw = worst if worst is not None and worst.get("attribute") == pareto_attr else _pv0

    # Mitigation-sweep Pareto: real post-processing strategies (global +
    # group thresholds for DP and equal opportunity), Pareto frontier via
    # the shared vfairness helper. Falls back to the threshold-only sweep
    # when no continuous score exists.
    def _mitigation():
        from vfairness.post_processing import mitigation_pareto

        score_col = model_score["column"]
        prim = pareto_attr
        # The rows where the swept attribute is recorded (regression R-B1).
        # Accuracy needs recorded outcomes: the labelled rows only.
        w_p, _, yt_p = _label_view(prim)
        if not score_col or score_col not in w_p.columns:
            raise ValueError("no continuous score")
        sp = pd.to_numeric(w_p[score_col], errors="coerce")
        if sp.notna().mean() < 0.5 or sp.nunique() < 5:
            raise ValueError("score not continuous")
        sens = w_p[prim].astype("string").fillna("missing").to_numpy()
        n = min(len(sens), len(sp))
        return mitigation_pareto(
            (yt_p[:n] if yt_p is not None else None), sp.to_numpy()[:n], sens[:n]
        )

    if polarity_flipped:
        # Both sweeps threshold the RAW score column; with predictions
        # inverted for an adverse-positive system the frontier would be
        # computed against the wrong direction. Skip honestly rather than
        # emit a misleading trade-off (a polarity-aware sweep is a planned
        # extension).
        pareto = {
            "available": False,
            "reason": (
                "The accuracy / fairness trade-off sweep is not yet "
                "polarity-aware, so it is skipped for systems where the "
                "positive prediction is the adverse outcome."
            ),
        }
    else:
        pareto = _safe(_mitigation, None)
        if pareto and pareto.get("available") and not pareto.get("attribute"):
            # Name the axis the sweep ran over so the UI and the report can
            # say which attribute the trade-off applies to.
            pareto["attribute"] = pareto_attr
        if not pareto or not pareto.get("available"):
            pareto = _safe(
                lambda: _pareto(
                    _axis_view(pareto_attr)[0],
                    df,
                    pareto_attr,
                    _pvw.get("referenceGroup") if _pvw else None,
                    _pvw.get("worstGroup") if _pvw else None,
                    label_col,
                    has_truth,
                    _axis_view(pareto_attr)[1],
                    score_col=model_score["column"],
                    score_reason=model_score["reason"],
                ),
                {
                    "available": False,
                    "reason": "The accuracy / fairness trade-off could not be computed.",
                },
                degraded=degradations,
                label="pareto",
            )
    if isinstance(pareto, dict):
        pareto["multiplicity"] = _pulse_multiplicity(
            df,
            _axis_view(pareto_attr),
            pareto_attr,
            has_truth=has_truth,
            polarity_flipped=polarity_flipped,
            min_group=min_group,
            score_col=model_score["column"],
            score_reason=model_score["reason"],
        )

    # 9. assurance-audit verdict -- the structured, audit-grade opinion
    #    (Unqualified/Qualified/Adverse/Disclaimer) + routed findings &
    #    recommendations + jurisdiction overlay + audit trail. Same engine
    #    the Navigator pre-fill consumes. Never raises.
    def _assurance():
        from vfairness.operations.reporting import build_assurance_verdict

        return build_assurance_verdict(
            schema=schema,
            per_variable=per_variable,
            metrics=metrics,
            bias=bias_findings,
            proxies=proxies,
            statistical=statistical,
            intersectional=intersectional,
            disparity_matrix=disparity_matrix,
            recommended=recommendation,
            domain=domain,
            jurisdiction=jurisdiction,
            has_truth=has_truth,
            artifact_hash=str(inputs.get("artifact_hash") or inputs.get("artifactHash") or "")
            or None,
            **_assurance_scope_inputs(inputs),
        )

    _p(7, "Composing the assurance verdict and recommendations", 96)
    assurance = _safe(
        _assurance,
        {
            "overall": "Disclaimer",
            "blocksDeployment": False,
            "oneLineVerdict": "The assurance verdict could not be assembled.",
            "findings": [],
            "recommendations": [],
            "metricsDeferred": {},
            "auditTrail": {},
        },
        degraded=degradations,
        label="assurance",
    )
    _opinion_no_better_than_verdict(assurance, per_variable)

    # A swallowed failure in any load-bearing stage means the analysis is
    # INCOMPLETE -- it must never present as a clean pass. Downgrade an
    # otherwise-clean opinion to a Disclaimer (insufficient basis), bump
    # the plain verdict tone to at least 'warn', and surface what failed.
    if degradations:
        try:
            if isinstance(verdict, dict):
                verdict["tone"] = _worst_tone(str(verdict.get("tone") or "pass"), "warn")
            if isinstance(assurance, dict):
                ov = str(assurance.get("overall") or "")
                if ov in ("", "Unqualified"):
                    assurance["overall"] = "Disclaimer"
                    assurance["oneLineVerdict"] = (
                        "Incomplete analysis: "
                        f"{len(degradations)} stage(s) could not be computed, "
                        "so a clean opinion cannot be issued. See degradations."
                    )
                else:
                    assurance["oneLineVerdict"] = (
                        str(assurance.get("oneLineVerdict") or "")
                        + " (Note: parts of the analysis could not be "
                        "computed; treat the verdict as a lower bound.)"
                    )
        except Exception:  # noqa: BLE001 -- post-processing is never fatal
            pass

    # 10. regulatory packaging (Phase 4: G-13 admissibility, G-18 LL144 +
    #     Art. 10 exports, G-24 ISO 24027 crosswalk, G-31 historical
    #     context, G-32 targets + reference disclosure, G-34 recheck).
    #     Bulk logic lives in regulatory.py; every stage is _safe so a
    #     collapse degrades and is recorded, never crashes the run.
    legal_admissibility = _safe(
        lambda: _regulatory.legal_admissibility(list(df.columns), domain, jurisdiction),
        _regulatory.uncovered_admissibility(jurisdiction, "legal admissibility stage collapsed"),
        degraded=degradations,
        label="legal_admissibility",
    )

    def _reg_score():
        # Continuous score for the LL144 above-median scoring rate; None
        # when no usable score column exists (the export then reports
        # null, never an invented rate).
        sc = model_score["column"]
        if not sc or sc not in work_all.columns:
            return None
        sp = pd.to_numeric(work_all[sc], errors="coerce")
        if sp.notna().mean() < 0.5 or sp.nunique() < 5:
            return None
        return sp.to_numpy(dtype=float)

    _score_arr = _safe(_reg_score, None)

    regulatory_exports = _safe(
        lambda: _regulatory.build_regulatory_exports(
            # The available-case frame (regression R-B1): the LL144 table
            # already excludes, per column, the rows whose value is missing
            # (its 'unknown' category), so it reads the same rows perVariable
            # does instead of only the rows with every attribute recorded.
            work=work_all,
            usable=usable,
            y_pred=y_pred_all,
            df=df,
            requested=requested,
            domain=domain,
            jurisdiction=jurisdiction,
            score=_score_arr,
            artifact_label=str(inputs.get("artifact_label") or inputs.get("artifactLabel") or ""),
            artifact_hash=str(inputs.get("artifact_hash") or inputs.get("artifactHash") or "")
            or None,
            schema=schema,
            data_quality=data_quality,
            verdict=verdict,
            bias_findings=bias_findings,
            interventions=interventions,
            has_truth=has_truth,
            calibration_available=bool(calibration.get("available")),
            output_type="binary",
        ),
        _regulatory.empty_exports("The regulatory export stage could not be computed."),
        degraded=degradations,
        label="regulatory_exports",
    )

    # BGL5 A-operations-3-b, 2026-09-29. This read
    # `bool((regulatory_exports.get("ll144") or {}).get("applicable"))`, and that
    # `bool()` is the flattening build_recheck's three states exist to survive.
    # `regulatory_exports` falls back to `_regulatory.empty_exports(...)` a few
    # lines up when the export stage collapses, and that block carries
    # `applicable=False` meaning "not evaluated", so the expression answered a
    # plain False: the statute screen ran and nothing matched. Measured before,
    # on the collapsed block this very function substitutes:
    #   _ll144_screen_state(collapsed)                         -> None
    #   bool((collapsed.get("ll144") or {}).get("applicable"))  -> False
    #   published recheck.basis -> "No annual audit statute matched this run, so
    #       the 6-month window is Pulse's default hygiene interval", warnings []
    # which is a legal finding nobody made, sealed into the payload at the
    # "recheck" key below. After: the basis reads "Whether an annual audit
    # statute applies could not be determined on this run ... this is NOT a
    # finding that none applies". The window is 6 months either way, so nothing
    # a caller schedules changes; what changes is that the payload stops
    # asserting the statute was tested. `_ll144_screen_state` is deliberately
    # module-private in regulatory.py (a public name adds a row to the measured
    # capability surface); a cross-module private helper is the house pattern.
    recheck = _safe(
        lambda: _regulatory.build_recheck(
            inputs, _regulatory._ll144_screen_state(regulatory_exports)
        ),
        {},
        degraded=degradations,
        label="recheck",
    )

    historical_context = _safe(
        lambda: _regulatory.historical_context(domain, jurisdiction),
        {"available": False, "reason": "The historical-context stage could not be computed."},
        degraded=degradations,
        label="historical_context",
    )

    targets = _safe(
        lambda: _regulatory.build_targets(per_variable, pulse_options.get("target_ratio")),
        {
            "targetRatio": None,
            "perAttribute": [],
            "note": "The four-fifths target stage could not be computed.",
        },
        degraded=degradations,
        label="targets",
    )

    reference_groups = _safe(
        lambda: _regulatory.build_reference_groups(_reference_requests, per_variable),
        {},
        degraded=degradations,
        label="reference_groups",
    )

    # The Theil half is covered only when it ran; a refused decomposition is
    # named under not covered with its reason (follow-up, 2026-11-29).
    _theil_block = individual_fairness.get("theil") or {}
    _theil_assessed = bool(_theil_block.get("available"))
    scope = build_scope_block(
        "tabular",
        covered=[
            "Selection-rate disparity with Newcombe score confidence intervals per "
            "protected attribute",
            "Full bias-taxonomy screen, proxy / leakage battery, and the "
            "statistical robustness battery (BH-FDR corrected)",
            f"Intersectional subgroups at n >= {min_group} (smaller cells "
            "excluded and listed transparently)",
        ]
        + (
            ["Ground-truth checks (equalized odds; calibration where a score exists)"]
            if has_truth
            else []
        )
        + (
            [
                "Per-group score calibration (Expected Calibration Error "
                "with the between-group gap reading)"
            ]
            if calibration.get("available")
            else []
        )
        + (
            [
                "Individual-fairness read: kNN decision consistency "
                f"(k={_IF_K} nearest neighbours on the non-protected "
                "features)"
                + (
                    " and the Theil between-group inequality decomposition"
                    if _theil_assessed
                    else ""
                )
            ]
            if individual_fairness.get("available")
            else []
        )
        + (
            [
                "Counterfactual flip test: the supplied model re-scored "
                "with each protected model input flipped, reporting the "
                "share of decisions that change"
            ]
            if (individual_fairness.get("counterfactual") or {}).get("available")
            else []
        )
        + (
            [
                "Label-quality screen: recorded favorable-outcome base "
                "rate per group"
                + (
                    " and inter-annotator agreement by group"
                    if (label_quality.get("annotatorAgreement") or {}).get("available")
                    else ""
                )
            ]
            if label_quality.get("available")
            else []
        )
        + (
            [
                "Error-cohort scan over feature-pair cohorts (worst "
                "misclassification pockets vs the baseline error rate)"
            ]
            if cohorts.get("available")
            else []
        ),
        not_covered=[
            "Causal identification: the causal view is a structural sketch, correlational only",
            "Multiclass and survival (time-to-event) outputs: Pulse reads binary, "
            "continuous and rank outputs; a multiclass decision is reduced to two "
            "outcomes (its declared favourable value, or the median of a numeric "
            "code) with no per-class analysis, and survival outcomes are not "
            "analysed yet",
            "Deployment, human-factors and systemic bias (NIST SP 1270): "
            "reachable only through the full assessment questionnaire",
        ]
        + (
            [
                "Theil between-group inequality decomposition: "
                + str(_theil_block.get("note") or "it did not run on this sample"),
            ]
            if individual_fairness.get("available") and not _theil_assessed
            else []
        )
        + [
            # An attribute under the proxy screen's size floor (follow-ups 3).
            f"Proxy screen for '{_pna.get('protectedAttribute')}': {_pna.get('reason')}"
            for _pna in (proxies.get("attributesNotAssessed") or [])
        ]
        + (
            []
            if has_truth
            else [
                "Ground-truth-dependent checks (equalized odds, calibration): "
                "no real outcome column was provided",
            ]
        )
        + (
            [
                "Counterfactual individual fairness (re-scoring each row "
                "with the protected attribute flipped through the supplied "
                "model): "
                + str(
                    (individual_fairness.get("counterfactual") or {}).get("reason")
                    or "the flip pass did not run on this dispatch"
                ),
            ]
            if (
                (inputs.get("model_base64") or inputs.get("endpoint_url"))
                and not (individual_fairness.get("counterfactual") or {}).get("available")
            )
            else []
        ),
        power_note=(
            "Findings reflect this sample only; groups below the "
            f"n >= {min_group} floor were excluded from per-group "
            "readings and are listed in the transparency sections."
        ),
    )
    # One honest scope line when the regulatory packaging actually ran.
    if isinstance(regulatory_exports, dict) and regulatory_exports.get("legalContextAsOf"):
        scope["covered"].append(
            "Regulatory packaging: column-level legal admissibility, the "
            "NYC LL144 impact-ratio table and the EU AI Act Art. 10 "
            "section draft (each only where applicable), the ISO/IEC TR "
            "24027 metric crosswalk, and a dated recheck window"
        )

    return {
        "success": True,
        "data": _jsonify(
            {
                "sourceKind": "tabular",
                "degradations": degradations,
                "adverseImpactScreen": adverse_impact_block,
                "dataQuality": data_quality,
                "dataPreparation": data_preparation,
                "schema": schema,
                "verdict": verdict,
                "assurance": assurance,
                "scope": scope,
                # Disparity-severity framework actually applied to this run.
                # GUIs MUST surface this so an auditor sees which legal basis
                # the tone/severity decisions rest on (EEOC 4/5ths vs EU
                # disparate-impact vs generic heuristic, etc.).
                "legalFramework": build_legal_framework_block(domain, jurisdiction),
                "perVariable": per_variable,
                # T3 / T2.3 output: per-attribute disparity after stratifying
                # by each other protected attribute (most-deconfounded gap is
                # the "adjusted" reading). Rows with significant=False here have
                # marginal disparities that are largely confounded by another
                # trait; rows with significant=True have robust adjusted gaps.
                "adjustedDisparity": adjusted_disparity,
                "legitimateDecomposition": legitimate_decomposition,
                "metrics": metrics,
                "bias": bias_findings,
                "temporalDrift": temporal_drift,
                "specification": specification,
                "disparityMatrix": disparity_matrix,
                "proxies": proxies,
                # G-52: findings with one cause grouped, and the remedy family
                # of each (bias[].diagnosisClass / remedyFamily / groupId).
                "findingGroups": finding_groups,
                "statistical": statistical,
                # G-12: per-group score calibration (ECE) with between-group
                # gaps; significant gaps also appear in `bias` as
                # calibration_disparity findings.
                "calibration": calibration,
                # G-38: label base-rate skew + inter-annotator agreement by
                # group; breaches appear in `bias` as label_baserate_skew /
                # annotator_disagreement findings.
                "labelQuality": label_quality,
                "selection": selection_block,
                **({"missingLabels": missing_labels} if missing_labels else {}),
                # G-25: kNN decision consistency + Theil between/within-group
                # inequality decomposition (plus the counterfactual flip block
                # when the supplied model took a protected input); breaches
                # appear in `bias` as individual_fairness / inequality_index /
                # counterfactual_flip findings.
                "individualFairness": individual_fairness,
                # G-35: depth-2 error-cohort scan (only against real outcomes);
                # a 2x-baseline worst cohort appears in `bias` as
                # cohort_error_concentration.
                "cohorts": cohorts,
                "intersectional": intersectional,
                "pareto": pareto,
                "causal": causal,
                "recommendedDefinition": recommendation,
                "interventions": interventions,
                # Phase-4 regulatory packaging (G-13/G-18/G-24/G-31/G-32/G-34).
                "legalAdmissibility": legal_admissibility,
                "regulatoryExports": regulatory_exports,
                "recheck": recheck,
                "historicalContext": historical_context,
                "targets": targets,
                "referenceGroups": reference_groups,
                "nextStep": (
                    "Convert this Pulse into a tracked assessment, then apply the "
                    "recommended controls below before relying on the system."
                ),
            }
        ),
    }
