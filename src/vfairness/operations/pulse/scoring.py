"""
Pulse model scoring (F-07)
==========================

Score an uploaded model (or a live scoring endpoint) over the audited
dataset to produce the ``prediction`` column the Pulse fairness battery
reads. This is the canonical home of the scoring ANALYSIS: feature
resolution, matrix building (including one-hot encoding of categorical
features), validation, and scored-frame assembly.

Canonical rule: ALL analysis lives in this library, and anything that
needs deployment-specific dependencies stays with the caller. Those
pieces are deserialising the model artifact, decrypting it if it is
stored encrypted, and calling a live endpoint. The caller supplies them
as a single ``build_predict`` callable, so this module never imports
host code and can be tested without any of it.

Categorical upgrade over the old consumer port
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The consumer's original matrix builder was numeric-only with median
imputation, which silently DROPPED every categorical feature. A model
audited without the features it actually uses can produce materially
distorted decisions, and the omission was invisible. New behavior:

* Categorical features are one-hot encoded (``pandas.get_dummies``,
  deterministic sorted column order, ``col=value`` names) whenever the
  model does not declare its own input columns. A model that declares
  ``feature_names_in_`` (passed by the caller as
  ``payload["expected_feature_names"]``) forbids the expansion, because
  the encoded column set could no longer match the declared contract.
* Every dropped or imputed feature is RECORDED as a degradation entry
  ``{"stage": "model_scoring", "detail": ...}`` so a distorted scoring
  basis can never read as a clean run.

Degradation contract
~~~~~~~~~~~~~~~~~~~~
``score_model_over_frame`` returns its degradations to the caller. The
consumer appends them to ``inputs["_scoring_degradations"]`` before it
calls ``run_pulse``; ``run_pulse`` merges that key into its own
degradations list IF present, so the verdict-downgrade machinery sees
scoring degradations exactly like stage collapses. (Until that merge is
wired in the orchestrator, the consumer also mirrors the details into
``inputs["scoring_notes"]`` and logs them, so nothing is silent.)

Counterfactual flip pass (G-25 remainder)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
This module is the only place with predict_fn access, so the
counterfactual half of individual fairness runs here: for every
protected attribute the model actually takes as an input (it can only
enter the feature spec through an explicit ``feature_columns`` contract
or the model's own ``feature_names_in_``; derived candidates exclude
protected attributes), re-score the full frame ONCE with that attribute
flipped and report how many decisions change. Results travel on the
same inputs side-channel as degradations (``inputs["_counterfactual_flips"]``,
consumed by ``run_pulse`` into the individualFairness block), so an
older consumer shim keeps working unchanged. When the model never sees
a protected attribute, the pass reports that the direct pathway is
invariant by construction and defers to the proxy battery for indirect
pathways; it never fabricates a flip on an attribute the model cannot
react to.

Proxy use pass (G-25, Pulse half)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
With the same predict access, the library's ``assess_proxy_use`` reads, per
protected attribute, which model inputs carry the group difference in the
model's scores (an exact additive decomposition with a bootstrap interval on
each contribution). The result travels on ``inputs["_proxy_use"]``;
``run_pulse`` marks each entry of its proxy screen with the state of that
feature (used by the model, not used, used and declared legitimate, could not
check). The pass has its own scoring budget, stated in the block: at most
``_PROXY_USE_MAX_MODEL_CALLS`` batch calls of at most ``_PROXY_USE_ROWS`` rows
over all attributes, with ``_PROXY_USE_PERMUTATIONS`` permutations lowered to
no fewer than ``_PROXY_USE_MIN_PERMUTATIONS`` when the model has many inputs;
an attribute that would go over is recorded as could not check, never run
with fewer permutations than that.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Mirrors the consumer's historical name lists (kept in lockstep with the
# Pulse handler's prediction/label detection so scoring never treats the
# decision or the ground truth as a model input).
# 'outcome', 'label' and 'target' are NOT decision names (R-06 audit,
# 2026-11-30): run_pulse reads exactly those as the ground truth, and a frame
# whose label was named 'outcome' was taken to carry a decision already, so the
# uploaded model was never scored and run_pulse refused it, or picked a feature
# such as 'credit_score' as the model's decision. They stay out of the model's
# inputs through _LABEL_NAMES.
_DECISION_NAMES = [
    "invite_decision",
    "decision",
    "prediction",
    "predicted",
    "y_pred",
    "approved",
    "hired",
    "selected",
    "result",
]
_LABEL_NAMES = [
    "true_qualification_score",
    "ground_truth",
    "y_true",
    "actual",
    "qualified",
    "label",
    "target",
    "outcome",
]

# One-hot guardrails: a categorical column is only encodable when it is a
# genuine low-cardinality category, not free text or an identifier.
_MAX_ONE_HOT_LEVELS = 20
_MAX_TEXT_MEAN_LEN = 64.0
_MIN_ROWS_FOR_DISTINCT_RULE = 5

# Counterfactual level-scan cap: an attribute with more observed levels
# than this is skipped honestly instead of spending one model call per
# level in triage (a 6-level scan already adds 6 batch calls).
_MAX_FLIP_LEVELS = 6

# Proxy-use scoring budget (G-25, Pulse half). The decomposition costs about
# n_permutations x n_model_inputs batch calls of at most _PROXY_USE_ROWS rows
# per protected attribute (plus a reference call, and the attribute's own flip
# when the model takes it). The base scoring run is one call over every row
# and the flip pass at most _MAX_FLIP_LEVELS per attribute, so this budget is
# the bulk of a Pulse run's model calls when a model is supplied; it is a
# fixed cap so an endpoint is never sent an open-ended number of requests.
_PROXY_USE_MAX_MODEL_CALLS = 1000
_PROXY_USE_ROWS = 200
_PROXY_USE_PERMUTATIONS = 25
_PROXY_USE_MIN_PERMUTATIONS = 10
_PROXY_USE_BOOTSTRAP = 500


def _degrade(degradations: List[Dict[str, str]], detail: str) -> None:
    degradations.append({"stage": "model_scoring", "detail": str(detail)})


def _has_named_decision(df: pd.DataFrame, protected: List[Any]) -> bool:
    """True only when the dataset carries an EXPLICITLY-named decision column
    (one of _DECISION_NAMES). Deliberately does NOT fall back to 'any binary
    column', which misfires on a binary feature or sensitive column and would
    wrongly skip scoring the uploaded model.
    """
    pa = {str(p).strip().lower() for p in protected}
    # A ground-truth label is never a decision, whichever list names it.
    names = set(_DECISION_NAMES) - set(_LABEL_NAMES)
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in names and cl not in pa:
            return True
    return False


def _candidate_columns(df: pd.DataFrame, protected: List[Any]) -> List[str]:
    """Non-protected, non-decision, non-label columns, in dataset order."""
    pa = {str(p).strip().lower() for p in protected}
    skip = pa | set(_DECISION_NAMES) | set(_LABEL_NAMES)
    return [c for c in df.columns if str(c).strip().lower() not in skip]


def _categorical_drop_reason(series: pd.Series) -> Optional[str]:
    """Reason string when a non-numeric column is NOT one-hot encodable,
    else None. Guards against free text, identifiers and empty columns.
    """
    non_null = series.dropna()
    if non_null.empty:
        return "the column is entirely empty"
    as_str = non_null.astype(str)
    n_unique = int(as_str.nunique())
    if n_unique > _MAX_ONE_HOT_LEVELS:
        return (
            "it has {0} distinct values (more than {1}); it looks like free "
            "text or an identifier, not an encodable category".format(n_unique, _MAX_ONE_HOT_LEVELS)
        )
    if len(as_str) >= _MIN_ROWS_FOR_DISTINCT_RULE and n_unique >= len(as_str):
        return (
            "every value is distinct; it looks like an identifier or "
            "free text, not an encodable category"
        )
    mean_len = float(as_str.str.len().mean())
    if mean_len > _MAX_TEXT_MEAN_LEN:
        return "its values average {0:.0f} characters; it looks like free text".format(mean_len)
    return None


def _split_spec(
    df: pd.DataFrame,
    ordered_cols: List[Tuple[str, str]],
    allow_one_hot: bool,
    degradations: List[Dict[str, str]],
) -> List[Tuple[str, str, str]]:
    """Turn ordered (dataset_col, model_col) pairs into a matrix spec.

    Returns ordered entries ``(kind, dataset_col, model_col)`` where kind is
    'num' or 'cat'. Non-numeric columns are kept as 'cat' only when one-hot
    encoding is allowed AND the column passes the usability guard; otherwise
    they are dropped WITH a recorded degradation (never silently).
    """
    spec: List[Tuple[str, str, str]] = []
    for ds_col, m_col in ordered_cols:
        if pd.api.types.is_numeric_dtype(df[ds_col]):
            spec.append(("num", ds_col, m_col))
            continue
        if not allow_one_hot:
            _degrade(
                degradations,
                (
                    "Feature '{0}' was dropped from model scoring: the model "
                    "declares its own numeric input columns (feature_names_in_), "
                    "so categorical one-hot encoding is disabled.".format(ds_col)
                ),
            )
            continue
        reason = _categorical_drop_reason(df[ds_col])
        if reason is not None:
            _degrade(
                degradations,
                (
                    "Feature '{0}' was dropped from model scoring: {1}. The "
                    "model was scored without it, which can distort its "
                    "decisions.".format(ds_col, reason)
                ),
            )
            continue
        spec.append(("cat", ds_col, m_col))
    return spec


def _resolve_feature_spec(
    df: pd.DataFrame,
    inputs: Dict[str, Any],
    expected_names: List[str],
    protected: List[Any],
    degradations: List[Dict[str, str]],
) -> List[Tuple[str, str, str]]:
    """Resolve the ordered feature spec the model scores on.

    Priority: explicit inputs['feature_columns'] (positional contract for
    endpoints, order preserved) -> the model's declared feature_names_in_
    (case-insensitively matched to dataset columns, numeric only) -> derived
    candidates in dataset order. When the model declares its own input
    columns, one-hot encoding is forbidden everywhere (the encoded column
    set could not match the declared contract).
    """
    allow_one_hot = not expected_names

    explicit = [c for c in (inputs.get("feature_columns") or []) if c in df.columns]
    if explicit:
        return _split_spec(df, [(c, c) for c in explicit], allow_one_hot, degradations)

    if expected_names:
        case_map = {str(c).lower(): c for c in df.columns}
        pairs: List[Tuple[str, str]] = []
        for expected in expected_names:
            ds_col = case_map.get(str(expected).lower())
            if ds_col is None:
                _degrade(
                    degradations,
                    (
                        "The model expects feature '{0}', which is not in the "
                        "dataset; it was dropped from scoring.".format(expected)
                    ),
                )
                continue
            if not pd.api.types.is_numeric_dtype(df[ds_col]):
                _degrade(
                    degradations,
                    (
                        "The model expects feature '{0}', but dataset column "
                        "'{1}' is not numeric; it was dropped from scoring "
                        "(one-hot encoding is disabled because the model "
                        "declares its own input columns).".format(expected, ds_col)
                    ),
                )
                continue
            pairs.append((ds_col, str(expected)))
        if pairs:
            return [("num", ds, m) for ds, m in pairs]
        # Nothing matched: fall through to derived columns (mirrors the
        # historical consumer behavior; the model's own name validation
        # will surface a clean error if the contract truly cannot be met).

    candidates = [(c, c) for c in _candidate_columns(df, protected)]
    return _split_spec(df, candidates, allow_one_hot, degradations)


def _build_matrix(
    df: pd.DataFrame,
    spec: List[Tuple[str, str, str]],
    notes: List[str],
    degradations: List[Dict[str, str]],
    categories: Optional[Dict[str, List[str]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Build the 2D float matrix for the ordered spec.

    Numeric columns: coerced to numeric, missing values imputed with the
    per-column median (0 for all-NaN columns) so sklearn-style models never
    see NaN. Categorical columns: one-hot encoded via pandas.get_dummies
    with deterministic (sorted) indicator order and 'col=value' names;
    missing categorical values become all-zero indicator rows. Every
    imputation is recorded as a degradation.

    ``categories`` optionally pins the indicator column set per
    categorical column (dataset column name -> level list). The
    counterfactual flip pass MUST pass the base frame's levels here: a
    swapped or level-assigned frame can carry fewer observed levels, and
    without pinning the encoded matrix would silently change width and
    column meaning under the model.

    Returns (X, encoded_model_column_names).
    """
    columns: List[np.ndarray] = []
    names: List[str] = []
    imputed: List[str] = []

    for kind, ds_col, m_col in spec:
        if kind == "num":
            s = pd.to_numeric(df[ds_col], errors="coerce")
            n_missing = int(s.isna().sum())
            median = s.median()
            fill = 0.0 if pd.isna(median) else float(median)
            if n_missing:
                # A column with no value has no median; it is filled with 0,
                # and the note said "the column median" for that too.
                imputed.append(
                    "'{0}' ({1} value(s) filled with {2})".format(
                        ds_col,
                        n_missing,
                        "the column median"
                        if not pd.isna(median)
                        else "0, because the column holds no value",
                    )
                )
            columns.append(s.fillna(fill).to_numpy(dtype=float))
            names.append(str(m_col))
        else:
            raw = df[ds_col]
            n_missing = int(raw.isna().sum())
            if n_missing:
                imputed.append(
                    "'{0}' ({1} missing value(s) encoded as all-zero indicators)".format(
                        ds_col, n_missing
                    )
                )
            as_str = raw.map(lambda v: np.nan if pd.isna(v) else str(v))
            dummies = pd.get_dummies(as_str, prefix=str(ds_col), prefix_sep="=", dtype=float)
            # get_dummies already emits sorted category order; re-sort so the
            # deterministic-order contract is explicit, not incidental.
            pinned = (categories or {}).get(str(ds_col))
            if pinned is not None:
                wanted = ["{0}={1}".format(ds_col, lev) for lev in sorted(str(x) for x in pinned)]
                dummies = dummies.reindex(wanted, axis=1, fill_value=0.0)
            else:
                dummies = dummies.reindex(sorted(dummies.columns), axis=1)
            for enc_name in dummies.columns:
                columns.append(dummies[enc_name].to_numpy(dtype=float))
                names.append(str(enc_name))
            notes.append(
                "One-hot encoded categorical feature '{0}' into {1} indicator column(s).".format(
                    ds_col, int(dummies.shape[1])
                )
            )

    if imputed:
        _degrade(
            degradations,
            "Imputed missing feature values before scoring: " + "; ".join(imputed) + ".",
        )

    X = np.column_stack(columns) if columns else np.empty((len(df), 0), dtype=float)
    return X, names


_MULTI_LEVEL_NOTE = (
    "Multi-level scan: the frame was scored once per level "
    "with every row assigned that level; flipRate is the "
    "share of rows whose decision is not identical across "
    "all assignments."
)

# The library's snake_case keys of a flip entry, in Pulse's camelCase.
_FLIP_KEYS = {
    "attribute": "attribute",
    "levels": "levels",
    "n_rows": "nRows",
    "n_unscored": "nUnscored",
    # Rows whose protected value is missing are not swapped and not counted as
    # "did not flip" (G2 audit, 2026-12-01); their count travels with nRows.
    "n_no_level": "nNoLevel",
    "score_scale": "scoreScale",
    "mean_abs_delta": "meanAbsDelta",
    "max_abs_delta": "maxAbsDelta",
    "model_calls": "modelCalls",
    "flip_rate": "flipRate",
    "threshold": "threshold",
    "note": "note",
    "worst_pair": "worstPair",
    "worst_pair_flip_rate": "worstPairFlipRate",
}


def _counterfactual_flip_pass(
    df: pd.DataFrame,
    spec: List[Tuple[str, str, str]],
    protected: List[Any],
    predict: Callable[[np.ndarray], Any],
    base_scores: np.ndarray,
    inputs: Dict[str, Any],
) -> None:
    """G-25 remainder: re-score the frame with each model-input protected
    attribute flipped and record decision-flip rates.

    The flip itself is the library's ``counterfactual_flip`` (G-30,
    ``evaluation/vfairness_metrics/individual.py``), shared with
    ``BiasDetector``; this function supplies the model through the same matrix
    encoding the base scores came from and words the result for Pulse.

    Writes the result to ``inputs["_counterfactual_flips"]`` (the same
    side-channel as scoring degradations); never raises past itself: a
    collapse is recorded as a degradation entry inside the block so the
    base scoring run is untouched.
    """
    from vfairness.evaluation.vfairness_metrics.individual import counterfactual_flip

    pa = {str(p).strip().lower() for p in protected}
    flip_cols = [ds for _k, ds, _m in spec if str(ds).strip().lower() in pa]

    # Pin every categorical indicator set to the BASE frame's levels so a
    # swapped or level-assigned frame encodes to the exact matrix layout
    # the model was scored with (a collapsed level set would silently
    # change the column meaning under the model).
    base_categories: Dict[str, List[str]] = {
        ds: [str(v) for v in pd.unique(df[ds].dropna().astype(str))]
        for kind, ds, _m in spec
        if kind == "cat"
    }

    def predict_frame(frame: pd.DataFrame) -> Any:
        X_f, _ = _build_matrix(frame, spec, [], [], categories=base_categories)
        return predict(X_f)

    res = counterfactual_flip(
        df,
        flip_cols,
        predict_frame,
        base_scores=base_scores,
        max_levels=_MAX_FLIP_LEVELS,
    )
    if res.get("not_applicable"):
        inputs["_counterfactual_flips"] = {
            "available": False,
            "notApplicable": True,
            "reason": res["reason"],
        }
        return
    per_attribute: List[Dict[str, Any]] = []
    for entry in res["per_attribute"]:
        row = {_FLIP_KEYS[k]: v for k, v in entry.items() if k in _FLIP_KEYS}
        if "worst_pair" in entry:
            row["note"] = _MULTI_LEVEL_NOTE
        per_attribute.append(row)
    inputs["_counterfactual_flips"] = {
        "available": bool(res["available"]),
        "perAttribute": per_attribute,
        "skipped": list(res["skipped"]),
        "modelCallsAdded": int(res["model_calls_added"]),
        "method": (
            "Each protected attribute the model takes as an input is "
            "counterfactually varied and the model re-scored: two-level "
            "attributes are swapped in one extra call; attributes with "
            "up to {0} levels get a per-level scan (one call per "
            "level). A changed decision on an otherwise identical row "
            "is direct evidence the decision depends on the protected "
            "attribute.".format(_MAX_FLIP_LEVELS)
        ),
    }
    if res.get("reason"):
        inputs["_counterfactual_flips"]["reason"] = res["reason"]


def _camel(key: str) -> str:
    head, *rest = str(key).split("_")
    return head + "".join(w[:1].upper() + w[1:] for w in rest)


def _camel_keys(obj: Any) -> Any:
    """Pulse words its blocks in camelCase; the library returns snake_case."""
    if isinstance(obj, dict):
        return {_camel(k): _camel_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_camel_keys(v) for v in obj]
    return obj


def _proxy_use_pass(
    df: pd.DataFrame,
    spec: List[Tuple[str, str, str]],
    protected: List[Any],
    predict: Callable[[np.ndarray], Any],
    inputs: Dict[str, Any],
) -> None:
    """G-25, Pulse half: which model inputs the model uses to carry each
    protected attribute, read by the library's ``assess_proxy_use``.

    Every model input that is not itself a protected attribute is a candidate;
    ``run_pulse`` joins the states onto its proxy screen. Writes
    ``inputs["_proxy_use"]``; never raises past itself.
    """
    from vfairness.preprocessing.bias_detection import assess_proxy_use

    pa = {str(p).strip().lower() for p in protected}
    features = [ds for _k, ds, _m in spec]
    candidates = {f: None for f in features if str(f).strip().lower() not in pa}
    attrs = [str(a) for a in protected if str(a) in df.columns]
    base_categories: Dict[str, List[str]] = {
        ds: [str(v) for v in pd.unique(df[ds].dropna().astype(str))]
        for kind, ds, _m in spec
        if kind == "cat"
    }
    declared = {
        str(f): "declared a legitimate factor in the Pulse inputs"
        for f in (inputs.get("legitimate_factors") or inputs.get("legitimateFactors") or [])
    }
    calls = {"n": 0}

    def predict_frame(frame: pd.DataFrame) -> Any:
        calls["n"] += 1
        X_f, _ = _build_matrix(frame, spec, [], [], categories=base_categories)
        return predict(X_f)

    budget: Dict[str, Any] = {
        "maxModelCalls": _PROXY_USE_MAX_MODEL_CALLS,
        "rowsPerCall": _PROXY_USE_ROWS,
        "nBootstrap": _PROXY_USE_BOOTSTRAP,
    }
    block: Dict[str, Any] = {
        "available": False,
        "modelFeatures": list(features),
        "attributes": {},
        "budget": budget,
        "method": (
            "For each protected attribute, the gap in the model's mean score between "
            "the highest- and lowest-scoring group is split exactly into per-input "
            "contributions (permutation Shapley values) with a bootstrap interval; an "
            "input is used when its contribution is away from zero with its interval "
            "and carries at least 10% of the group difference the inputs produce "
            "(assess_proxy_use)."
        ),
    }
    inputs["_proxy_use"] = block
    if not candidates or not attrs:
        block["reason"] = (
            "The model takes no input besides the protected attributes, so no feature "
            "can carry one of them into its scores."
            if not candidates
            else "No protected attribute is a column of the scored frame."
        )
        return

    def estimate(perms: int, attr: str) -> int:
        # The decomposition's calls, its reference call, and the attribute's
        # own flip when the model takes it (at most _MAX_FLIP_LEVELS calls).
        direct = _MAX_FLIP_LEVELS if attr in features else 0
        return perms * len(features) + 2 + direct

    n_perm = _PROXY_USE_PERMUTATIONS
    while n_perm > _PROXY_USE_MIN_PERMUTATIONS and sum(estimate(n_perm, a) for a in attrs) > (
        _PROXY_USE_MAX_MODEL_CALLS
    ):
        n_perm -= 1
    budget["nPermutations"] = n_perm
    skipped: List[str] = []
    for attr in attrs:
        need = estimate(n_perm, attr)
        if calls["n"] + need > _PROXY_USE_MAX_MODEL_CALLS:
            skipped.append(attr)
            block["attributes"][attr] = {
                "protectedAttribute": attr,
                "status": "could_not_check",
                "reason": (
                    "Over the proxy-use scoring budget of {0} model calls: reading this "
                    "attribute would take about {1} more with {2} model inputs.".format(
                        _PROXY_USE_MAX_MODEL_CALLS, need, len(features)
                    )
                ),
            }
            continue
        before = calls["n"]
        res = assess_proxy_use(
            df,
            attr,
            candidates,
            predict_frame,
            features,
            declared_legitimate=declared,
            n_permutations=n_perm,
            max_rows=_PROXY_USE_ROWS,
            n_bootstrap=_PROXY_USE_BOOTSTRAP,
        )
        entry = _camel_keys(res)
        entry["modelCalls"] = calls["n"] - before
        block["attributes"][attr] = entry
    budget["modelCallsUsed"] = calls["n"]
    block["skipped"] = skipped
    block["available"] = any(a.get("status") == "measured" for a in block["attributes"].values())


def score_model_over_frame(
    df: pd.DataFrame,
    inputs: Dict[str, Any],
    payload: Dict[str, Any],
    build_predict: Callable[[Dict[str, Any], List[str]], Tuple[Callable[[np.ndarray], Any], str]],
) -> Tuple[pd.DataFrame, Optional[List[str]], List[str], List[Dict[str, str]]]:
    """Score an uploaded model or live endpoint over ``df``.

    Args:
        df: The audited dataset.
        inputs: Pulse run inputs (protected_attributes, feature_columns,
            model_format, auth fields, ...).
        payload: Caller-resolved scoring inputs. Recognized keys:
            ``model_base64`` (resolved plaintext base64; envelope decryption
            is consumer-side), ``endpoint_url``, and
            ``expected_feature_names`` (the model's feature_names_in_ as a
            plain list; extracting it requires deserialising the model, a
            consumer dep, so the caller passes the list).
        build_predict: Injected factory, signature
            ``build_predict(scoring_payload, model_cols) -> (predict, source)``
            where ``predict(X_2d) -> 1D scores``. The consumer passes its
            ``_build_predict_from_payload`` (model loading and endpoint
            transport stay consumer-side).

    Returns:
        ``(scored_df, feature_columns, notes, degradations)``.
        feature_columns are DATASET-level column names the model scored on
        (categoricals listed by their original name, not their indicator
        expansions) so the in-Pulse XAI chapter dispatches on the same
        columns; None when there is no model/endpoint (no-op). notes are
        JSON-safe plain-language strings. degradations entries are
        ``{"stage": "model_scoring", "detail": str}``; the caller appends
        them to ``inputs["_scoring_degradations"]`` for run_pulse to merge.

    Raises:
        ValueError: no usable feature columns, the model returned the
            wrong number of scores, or no finite score at all (a NaN or
            infinite score on some rows is a degradation, with the rows
            left without a decision). Transport/model errors from
            ``build_predict`` propagate untouched.
    """
    inputs = inputs or {}
    payload = payload or {}
    notes: List[str] = []
    degradations: List[Dict[str, str]] = []

    model_b64 = payload.get("model_base64") or inputs.get("model_base64")
    endpoint = payload.get("endpoint_url") or inputs.get("endpoint_url")
    if not model_b64 and not endpoint:
        return df, None, notes, degradations

    protected = list(inputs.get("protected_attributes") or [])
    expected_names = [str(n) for n in (payload.get("expected_feature_names") or [])]

    spec = _resolve_feature_spec(df, inputs, expected_names, protected, degradations)
    if not spec:
        raise ValueError("no usable feature columns available to score the model on")
    feature_columns = [ds_col for _kind, ds_col, _m in spec]

    # If the dataset already carries a NAMED decision column, keep it (do
    # not rescore), but still surface the feature columns so the XAI
    # chapter can run on them.
    if _has_named_decision(df, protected):
        notes.append(
            "Dataset already carries a named decision column; the model was not rescored over it."
        )
        inputs["_counterfactual_flips"] = {
            "available": False,
            "notApplicable": True,
            "reason": (
                "The dataset already carries a named decision column, so "
                "the model was not re-scored; a flip test compares the "
                "model's own outputs and cannot run against stored "
                "decisions."
            ),
        }
        inputs["_proxy_use"] = {
            "available": False,
            "notApplicable": True,
            "reason": (
                "The dataset already carries a named decision column, so the "
                "model was not re-scored; which inputs the model uses says "
                "nothing about decisions it did not make."
            ),
        }
        return df, feature_columns, notes, degradations

    X, model_cols = _build_matrix(df, spec, notes, degradations)
    if X.shape[1] == 0:
        raise ValueError("no usable feature columns available to score the model on")

    scoring_payload = {
        "model_base64": model_b64,
        "model_format": inputs.get("model_format", "joblib"),
        "endpoint_url": endpoint,
        "auth_type": inputs.get("auth_type", "none"),
        "auth_token": inputs.get("auth_token"),
        "response_mapping_key": inputs.get("response_mapping_key", "predictions"),
    }
    predict, source = build_predict(scoring_payload, model_cols)
    # The factory is injected and also receives the endpoint and auth token, so
    # whatever string it returns must never reach a log line or a report note
    # verbatim. Only fixed labels are printed (CodeQL
    # py/clear-text-logging-sensitive-data, 2026-10-01).
    if source == "endpoint":
        source_label = "endpoint"
    elif source == "upload":
        source_label = "uploaded"
    else:
        source_label = "injected"
    scores = np.asarray(predict(X), dtype=float).ravel()
    if len(scores) != len(df):
        raise ValueError("model returned {0} scores for {1} rows".format(len(scores), len(df)))
    # A NaN OR INFINITE SCORE IS NO SCORE (G2 audit, 2026-12-01). Only the
    # length was checked, so a model that answered NaN for every row was
    # reported as "Scored ... over 200 rows" with no degradation, and run_pulse
    # then dropped those rows or refused with "Needs at least two groups with
    # data" without saying the model produced nothing. An infinite score is
    # set to NaN as well: thresholded, it would read as a decision.
    finite = np.isfinite(scores)
    n_missing = int((~finite).sum())
    if len(scores) and n_missing == len(scores):
        raise ValueError(
            "the {0} model returned no finite score for any of the {1} rows (NaN or "
            "infinite on every row), so no decision was scored".format(source_label, len(scores))
        )
    scores = np.where(finite, scores, np.nan)

    out = df.copy()
    out["prediction"] = scores
    notes.append(
        "Scored {0} model over {1} rows on {2} feature column(s) "
        "({3} model input(s) after encoding).".format(
            source_label, int(len(out)) - n_missing, len(feature_columns), int(X.shape[1])
        )
    )
    if n_missing:
        _degrade(
            degradations,
            "The {0} model returned no finite score (NaN or infinite) for {1} of {2} "
            "rows; those rows carry no decision and are left out of every "
            "measurement.".format(source_label, n_missing, len(scores)),
        )
        notes[-1] += " {0} of {1} rows got no finite score and carry no decision.".format(
            n_missing, len(scores)
        )
    log.info("[pulse-scoring] %s", notes[-1])

    # G-25 remainder: the counterfactual flip pass. A collapse here must
    # never lose the base scoring run, so it degrades instead of raising.
    try:
        _counterfactual_flip_pass(df, spec, protected, predict, scores, inputs)
    except Exception as exc:  # noqa: BLE001
        _degrade(
            degradations,
            "The counterfactual flip pass could not be completed: "
            "{0}. The base scoring run is unaffected.".format(exc),
        )
        inputs["_counterfactual_flips"] = {
            "available": False,
            "reason": "The counterfactual flip pass collapsed; see the degradations list.",
        }
    # G-25, Pulse half: proxy use, under its own budget. A collapse degrades.
    try:
        _proxy_use_pass(df, spec, protected, predict, inputs)
    except Exception as exc:  # noqa: BLE001
        _degrade(
            degradations,
            "The proxy-use pass could not be completed: {0}. The base scoring run "
            "is unaffected.".format(exc),
        )
        inputs["_proxy_use"] = {
            "available": False,
            "reason": "The proxy-use pass collapsed; see the degradations list.",
        }
    return out, feature_columns, notes, degradations
