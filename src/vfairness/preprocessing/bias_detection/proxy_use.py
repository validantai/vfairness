"""Proxy use: does the audited model use a feature that stands in for a protected attribute?

G-25 (2026-11-23). The proxy screen (``identify_proxy_variables``) finds
features ASSOCIATED with a protected attribute. Association alone says a
feature could carry the attribute into a decision; it does not say the model
uses it that way. Datta, Fredrikson, Ko, Mardziel and Sen (CCS 2017) define
proxy use as both: a feature associated with the attribute AND influential on
the model's output. This module reads the second half on the model itself.

For each protected attribute it decomposes the gap in the model's mean score
between the highest- and the lowest-scoring group into per-feature shares
with the library's exact additive decomposition (``fairness_decomposition``,
permutation Shapley values), with a bootstrap interval on each share, and
gives every screened feature one of these states:

* ``could_be_proxy_no_model_access``: associated, and no model was supplied,
  so whether the model uses it was not checked;
* ``used_by_model``: the feature's contribution is away from zero with its
  interval, and it carries at least ``contribution_share`` (10% by default,
  the bar ``fairness_decomposition`` flags at) of the group difference the
  model's inputs produce in either direction (the sum of every input's
  absolute contribution), so a proxy whose push is offset by another feature
  is still found;
* ``not_used``: the feature is not a model input, or its whole interval lies
  under the bar, or no input moves the groups' scores apart at all;
* ``used_declared_legitimate``: would be ``used_by_model``, and the user
  declared it legitimate (a kept feature with a written rationale, a variable
  typed legitimate in a causal model): the business-necessity exemption of
  Yeom, Datta and Fredrikson (NeurIPS 2018), reported, never hidden;
* ``could_not_check``: the decomposition could not be made, or the interval of
  the feature's share straddles the bar. Never read as not used.

Separately, when the model takes the protected attribute itself as an input,
``direct_use`` holds the counterfactual flip (``individual.counterfactual_flip``):
the share of decisions that change when only that attribute is changed. Direct
use and proxy use are reported apart.

The exact program of Yeom et al. for linear and logistic models (a quantitative
proxy-use measure with a removal step) is not implemented here.

References:
    - Datta, A., Fredrikson, M., Ko, G., Mardziel, P., & Sen, S. (2017). Use
      privacy in data-driven systems: Theory and experiments with machine
      learnt programs. CCS.
    - Yeom, S., Datta, A., & Fredrikson, M. (2018). Hunting for discriminatory
      proxies in linear regression models. NeurIPS.
    - Lundberg, S. M. (2020). Explaining quantitative measures of fairness.
      Fair & Responsible AI workshop, CHI (the additive decomposition).
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..._favourable import ABSENCE_SPELLINGS
from ._encoding import _attribute_values, _complete_rows

#: The five states a screened feature can be in.
STATE_NO_MODEL_ACCESS = "could_be_proxy_no_model_access"
STATE_USED = "used_by_model"
STATE_NOT_USED = "not_used"
STATE_USED_DECLARED_LEGITIMATE = "used_declared_legitimate"
STATE_COULD_NOT_CHECK = "could_not_check"
PROXY_USE_STATES = (
    STATE_NO_MODEL_ACCESS,
    STATE_USED,
    STATE_NOT_USED,
    STATE_USED_DECLARED_LEGITIMATE,
    STATE_COULD_NOT_CHECK,
)

#: Status of a whole reading, the evidence record's three words.
STATUS_MEASURED = "measured"
STATUS_COULD_NOT_CHECK = "could_not_check"
STATUS_NOT_RUN = "not_run"

#: Share of the gap a feature must carry to count as used (fairness_decomposition's bar).
DEFAULT_CONTRIBUTION_SHARE = 0.10

#: Fewest decomposed rows each compared group needs before a verdict is read: the
#: library's "do not interpret the rate" tier (``_statistics.UNDERPOWERED_THRESHOLD``).
DEFAULT_MIN_GROUP_SIZE = 10

_NOT_A_MODEL_INPUT = "not a model input, so the model cannot use it"


def _encode(frame: pd.DataFrame) -> tuple:
    """A float matrix of the model's inputs, and how to turn it back into a frame.

    Numeric columns pass as they are. Any other column passes as its category
    codes; the decoder rounds a code to the nearest valid one, so the reference
    row of the attribution (a column mean) is always a real category.
    """
    cols: List[np.ndarray] = []
    levels: Dict[str, Optional[np.ndarray]] = {}
    for c in frame.columns:
        s = frame[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            cols.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=float))
            levels[str(c)] = None
        else:
            cat = pd.Categorical(s)
            codes = cat.codes.astype(float)
            codes[codes < 0] = np.nan
            cols.append(codes)
            levels[str(c)] = np.asarray(cat.categories, dtype=object)
    X = np.column_stack(cols) if cols else np.empty((len(frame), 0))
    names = [str(c) for c in frame.columns]

    def decode(X2: np.ndarray) -> pd.DataFrame:
        out: Dict[str, Any] = {}
        for j, name in enumerate(names):
            col = np.asarray(X2[:, j], dtype=float)
            lv = levels[name]
            if lv is None:
                out[name] = col
            else:
                idx = np.clip(np.rint(np.nan_to_num(col, nan=-1.0)), -1, len(lv) - 1).astype(int)
                out[name] = np.where(idx >= 0, lv[np.maximum(idx, 0)], None)
        return pd.DataFrame(out, columns=names)

    return X, names, decode


def _state_without_model(
    candidates: Mapping[str, Optional[float]], declared: Mapping[str, str]
) -> List[Dict[str, Any]]:
    return [
        {
            "feature": f,
            "association": assoc,
            "state": STATE_NO_MODEL_ACCESS,
            "declared_legitimate": declared.get(f),
            "reason": "no model was supplied, so whether the model uses it was not checked",
        }
        for f, assoc in candidates.items()
    ]


def assess_proxy_use(
    df: pd.DataFrame,
    protected_attribute: str,
    candidates: Mapping[str, Optional[float]],
    predict: Optional[Callable[[pd.DataFrame], Any]] = None,
    model_features: Optional[Sequence[str]] = None,
    *,
    declared_legitimate: Optional[Mapping[str, str]] = None,
    contribution_share: float = DEFAULT_CONTRIBUTION_SHARE,
    n_permutations: int = 25,
    max_rows: int = 200,
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    random_state: int = 0,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> Dict[str, Any]:
    """Whether the model uses each screened feature as a proxy for one attribute.

    Args:
        df: The rows, with ``protected_attribute`` and the model's inputs.
        protected_attribute: The attribute the candidates are associated with.
        candidates: Feature to its measured association with the attribute (as
            the proxy screen reported it; None when not measured).
        predict: The model: takes a frame of ``model_features`` (in that order)
            and returns one score per row, a probability preferred. Without it
            every candidate is ``could_be_proxy_no_model_access``.
        model_features: The columns the model takes. A candidate outside them
            is ``not_used``. Required with ``predict``.
        declared_legitimate: Feature to the user's stated basis for keeping it
            (a Feature Analysis rationale, a causal model's legitimate type).
        contribution_share: Share of the gap a feature must carry to be used.
        n_permutations, max_rows: Attribution budget, passed to
            ``fairness_decomposition`` (a larger frame is read on a seeded
            stratified sample of ``max_rows`` rows, and the result says so).
        n_bootstrap, confidence: The interval on each share.
        random_state: Seed of the sample, the permutations and the bootstrap.
        min_group_size: Fewest decomposed rows each of the two compared groups
            needs (default 10). Below it every model input is
            ``could_not_check``: the bootstrap of a group of one or two rows
            has no spread, so its interval would read as certainty.

    Rows whose attribute is absent, or spelled as absence ('None', 'nan', the
    blank string), belong to no group: they are left out of the comparison and
    counted in ``n_rows_no_readable_attribute``.

    Returns:
        A dict with ``protected_attribute``, ``status`` (``measured``,
        ``could_not_check`` or ``not_run``), ``reason`` where not measured,
        ``model_access``, ``features`` (one entry per candidate with
        ``feature``, ``association``, ``state``, ``reason`` and, where the
        decomposition ran, ``contribution``, ``contribution_ci``, ``share``,
        ``share_ci``, ``in_model``, ``declared_legitimate``), ``decomposition``
        (the compared groups, the gap with its interval, the rows used,
        ``additivity_verified`` and the notes) and ``direct_use`` (the
        counterfactual flip of the attribute when it is a model input).
    """
    from vfairness.evaluation.vfairness_metrics._statistics import validate_parameter

    # A share lies in [0, 1]. A NaN one was accepted: every feature read
    # could_not_check under status measured, and the NaN was echoed (G2 audit,
    # 2026-12-01).
    contribution_share = validate_parameter(
        contribution_share,
        "contribution_share",
        low_inclusive=True,
        high_inclusive=True,
        fn="assess_proxy_use",
    )
    # The attribution budget is the caller's setting, so a budget that measures
    # nothing is refused by name. 0 used to come back as could_not_check with
    # "check that `predict` returns finite scores", blaming a model that was
    # never at fault (G2 consolidation, 2026-12-01); 1.5 was read as 1.
    from vfairness.evaluation.vfairness_metrics._statistics import _whole_count
    from vfairness.exceptions import ConfigurationError

    n_permutations = _whole_count("assess_proxy_use", "n_permutations", n_permutations)
    if n_permutations < 1:
        raise ConfigurationError(
            f"assess_proxy_use: n_permutations must be at least 1, got {n_permutations}: "
            "no feature ordering would be sampled, so no contribution could be measured"
        )
    declared = {str(k): str(v) for k, v in (declared_legitimate or {}).items()}
    cands = {str(k): (None if v is None else float(v)) for k, v in candidates.items()}
    out: Dict[str, Any] = {
        "protected_attribute": str(protected_attribute),
        "model_access": predict is not None,
        "contribution_share": float(contribution_share),
        "method": (
            "Exact additive decomposition of the gap in the model's mean score between the "
            "highest- and lowest-scoring group into per-feature contributions (permutation "
            "Shapley values, fairness_decomposition), with a bootstrap interval over the "
            "compared rows; a screened feature is used when its contribution is away from "
            "zero with its interval and carries at least the stated share of the group "
            "difference the model's inputs produce in either direction"
        ),
    }
    if predict is None:
        out.update(
            status=STATUS_NOT_RUN,
            reason="no model access: proxy use needs the model's predictions",
            features=_state_without_model(cands, declared),
            direct_use={"status": STATUS_NOT_RUN, "reason": "no model access"},
        )
        return out
    feats = [str(c) for c in (model_features or [])]
    missing = [c for c in feats if c not in df.columns]
    if not feats or missing:
        reason = (
            "no model_features were given with the model"
            if not feats
            else f"model input(s) {missing} are not columns of the frame"
        )
        out.update(
            status=STATUS_COULD_NOT_CHECK,
            reason=reason,
            features=[
                {
                    "feature": f,
                    "association": a,
                    "state": STATE_COULD_NOT_CHECK,
                    "declared_legitimate": declared.get(f),
                    "reason": reason,
                }
                for f, a in cands.items()
            ],
            direct_use={"status": STATUS_COULD_NOT_CHECK, "reason": reason},
        )
        return out
    if protected_attribute not in df.columns:
        raise ValueError(f"protected_attribute {protected_attribute!r} is not a column")

    # An absence spelling is not a group. 'None' used to be compared as the
    # disadvantaged group while a real group was never looked at (P2 audit).
    # Nor is an infinite value (G2-R3 re-audit, 2026-12-01): inf became a group
    # 'inf', chosen as the advantaged group of the decomposition, and was
    # counted nowhere. The shared attribute reader reads it as missing.
    attr_values, n_inf_attr = _attribute_values(df[protected_attribute])
    attr_text = attr_values.astype("string").str.strip().str.lower()
    readable = attr_values.notna() & ~attr_text.isin(ABSENCE_SPELLINGS)
    out["n_rows_no_readable_attribute"] = int((~readable).sum())
    out["n_rows_non_finite_attribute"] = n_inf_attr
    if n_inf_attr:
        warnings.warn(
            f"assess_proxy_use: {n_inf_attr} row(s) hold an infinite value of "
            f"'{protected_attribute}'; an infinity is no group, so they are left out with the "
            "rows that have no attribute value.",
            UserWarning,
            stacklevel=2,
        )
    rows = df[readable.to_numpy()]
    # An infinite model input is no value (the shared reader of the proxy
    # functions, G2-R2 re-audit, 2026-12-01): such a row was decomposed with
    # the infinity in it, and a column mean of inf became the reference row.
    # The rows are left out and counted by column; an empty input is still the
    # model's to read.
    finite_rows, n_inf, inf_by_column = _complete_rows(rows[feats], drop_missing=False)
    out["n_rows_non_finite_input"] = n_inf
    if n_inf:
        out["non_finite_cells_by_column"] = inf_by_column
        warnings.warn(
            f"assess_proxy_use: {n_inf} row(s) hold an infinite model input ({inf_by_column}) "
            "and are left out of the decomposition.",
            UserWarning,
            stacklevel=2,
        )
        rows = rows.loc[finite_rows.index]
    rows = rows.reset_index(drop=True)
    model_frame = rows[feats]
    X, names, decode = _encode(model_frame)

    def predict_matrix(X2: np.ndarray) -> np.ndarray:
        return np.asarray(predict(decode(np.asarray(X2, dtype=float))), dtype=float).ravel()

    out["direct_use"] = _direct_use(model_frame, protected_attribute, predict)

    from vfairness.evaluation.vfairness_metrics.fairness_decomposition import (
        fairness_decomposition,
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dec = fairness_decomposition(
                predict_matrix,
                X,
                rows[protected_attribute].astype(str).to_numpy(),
                feature_names=names,
                n_permutations=n_permutations,
                max_rows=max_rows,
                random_state=random_state,
                proxy_contribution_share=contribution_share,
                n_bootstrap=n_bootstrap,
                confidence=confidence,
            )
    except Exception as exc:  # noqa: BLE001 - a model that cannot be read is a could-not-check
        reason = f"the decomposition could not be made: {exc}"
        out.update(
            status=STATUS_COULD_NOT_CHECK,
            reason=reason,
            features=[
                _not_input(f, a, declared)
                if f not in feats
                else {
                    "feature": f,
                    "association": a,
                    "state": STATE_COULD_NOT_CHECK,
                    "in_model": True,
                    "declared_legitimate": declared.get(f),
                    "reason": reason,
                }
                for f, a in cands.items()
            ],
        )
        return out

    total = float(dec.total_disparity)
    gross = float(sum(abs(float(v)) for v in dec.per_feature.values()))
    out["decomposition"] = {
        "group_advantaged": dec.group_advantaged,
        "group_disadvantaged": dec.group_disadvantaged,
        "total_disparity": total,
        "total_disparity_ci": dec.total_disparity_ci,
        "gross_contribution": gross,
        "n": dec.n,
        "n_rows_supplied": dec.n_rows_supplied,
        "subsampled": dec.subsampled,
        "n_advantaged": dec.n_advantaged,
        "n_disadvantaged": dec.n_disadvantaged,
        "additivity_verified": dec.additivity_verified,
        "flagged_by_decomposition": list(dec.flagged_proxies),
        "n_permutations": int(n_permutations),
        "n_bootstrap": dec.n_bootstrap,
        "notes": list(dec.notes),
    }
    small = {
        str(name): int(n)
        for name, n in (
            (dec.group_advantaged, dec.n_advantaged),
            (dec.group_disadvantaged, dec.n_disadvantaged),
        )
        if int(n) < int(min_group_size)
    }
    if small:
        # A group of one or two decomposed rows has no bootstrap spread: its
        # interval collapses to the point and every verdict would rest on it.
        reason = (
            "the compared group(s) "
            + ", ".join(f"'{g}' ({n} row(s))" for g, n in small.items())
            + f" hold fewer than min_group_size={int(min_group_size)} decomposed rows, so "
            "the interval of each contribution cannot be read and no use is graded"
        )
        out.update(
            status=STATUS_COULD_NOT_CHECK,
            reason=reason,
            features=[
                _not_input(f, a, declared)
                if f not in feats
                else {
                    "feature": f,
                    "association": a,
                    "state": STATE_COULD_NOT_CHECK,
                    "in_model": True,
                    "declared_legitimate": declared.get(f),
                    "reason": reason,
                }
                for f, a in cands.items()
            ],
        )
        return out
    features: List[Dict[str, Any]] = []
    for f, assoc in cands.items():
        if f not in feats:
            features.append(_not_input(f, assoc, declared))
            continue
        contribution = float(dec.per_feature[f])
        ci = dec.per_feature_ci.get(f)
        share = contribution / total if abs(total) > 1e-9 else None
        entry: Dict[str, Any] = {
            "feature": f,
            "association": assoc,
            "in_model": True,
            "contribution": contribution,
            "contribution_ci": ci,
            "share": share,
            "share_ci": dec.per_feature_share_ci.get(f),
            "share_of_gross": (abs(contribution) / gross) if gross > 1e-12 else None,
            "declared_legitimate": declared.get(f),
        }
        toward = dec.group_advantaged if contribution >= 0 else dec.group_disadvantaged
        entry["toward_group"] = toward
        state, reason = _state(contribution, ci, gross, contribution_share, f"'{toward}'")
        if state == STATE_USED and f in declared:
            state = STATE_USED_DECLARED_LEGITIMATE
            reason += f"; declared legitimate: {declared[f]}"
        entry.update(state=state, reason=reason)
        features.append(entry)
    out.update(status=STATUS_MEASURED, features=features)
    return out


def _not_input(f: str, assoc: Optional[float], declared: Mapping[str, str]) -> Dict[str, Any]:
    return {
        "feature": f,
        "association": assoc,
        "in_model": False,
        "state": STATE_NOT_USED,
        "declared_legitimate": declared.get(f),
        "reason": _NOT_A_MODEL_INPUT,
    }


def _state(
    contribution: float,
    ci: Optional[List[float]],
    gross: float,
    bar: float,
    toward: str,
) -> tuple:
    """(state, reason) of one model input from its contribution to the group difference.

    ``gross`` is the sum of every input's absolute contribution: the group
    difference the model's inputs produce in either direction. A feature that
    pushes the groups apart while another pushes them together is still used,
    so the bar is a share of ``gross``, not of the net gap.
    """
    if not np.isfinite(gross) or not np.isfinite(contribution):
        return STATE_COULD_NOT_CHECK, "the contributions are not finite numbers"
    if gross <= 1e-12:
        return (
            STATE_NOT_USED,
            "no model input moves the compared groups' scores apart, so none carries the "
            "attribute into the score",
        )
    if ci is None:
        return STATE_COULD_NOT_CHECK, "the interval of its contribution could not be computed"
    share = abs(contribution) / gross
    if (ci[0] > 0 or ci[1] < 0) and share >= bar:
        return (
            STATE_USED,
            f"carries {share:.0%} of the group difference the model's inputs produce "
            f"(bar {bar:.0%}), toward {toward}, away from zero with its interval",
        )
    if max(abs(ci[0]), abs(ci[1])) < bar * gross:
        return (
            STATE_NOT_USED,
            f"carries {share:.0%} of the group difference the model's inputs produce, below "
            f"the {bar:.0%} bar with its interval",
        )
    return (
        STATE_COULD_NOT_CHECK,
        f"carries {share:.0%} of the group difference the model's inputs produce, but its "
        f"interval reaches zero or the {bar:.0%} bar, so use is not settled",
    )


def _direct_use(
    model_frame: pd.DataFrame,
    protected_attribute: str,
    predict: Callable[[pd.DataFrame], Any],
) -> Dict[str, Any]:
    """The counterfactual flip of the attribute, when the model takes it."""
    from vfairness.evaluation.vfairness_metrics.individual import counterfactual_flip

    if protected_attribute not in model_frame.columns:
        return {
            "status": STATUS_NOT_RUN,
            "not_applicable": True,
            "reason": (
                f"the model does not take '{protected_attribute}' as an input, so it cannot use "
                "it directly; use through other features is the proxy reading"
            ),
        }
    try:
        res = counterfactual_flip(model_frame, [protected_attribute], predict)
    except Exception as exc:  # noqa: BLE001 - a model call that fails is a could-not-check
        return {"status": STATUS_COULD_NOT_CHECK, "reason": f"the flip could not be run: {exc}"}
    res = dict(res)
    res["status"] = STATUS_MEASURED if res.get("available") else STATUS_COULD_NOT_CHECK
    return res
