"""
Individual-level counterfactuals via DoWhy's GCM module.

Answers "What would Y have been for this individual under treatment = a' instead
of a?" -- the canonical counterfactual fairness query (Kusner et al., 2017).

CAVEAT: GCM fits an additive-noise structural causal model. If the true mechanism
is multiplicative or involves heavy-tailed noise, counterfactuals will be biased
and there is no warning at runtime. Always pair with refutation results before
acting on individual counterfactuals.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from vfairness._json_boundary import _null_for_json

from ..._triage import is_measured
from ._groups import _groups_for, _listing, _match_group

#: What ``str()`` of an absent value mints. A factual record that reached this
#: function through a CSV, a JSON round trip or a DataFrame ``.to_dict()`` can
#: carry the WORD rather than the absence, and ``float('nan')`` of it raises
#: while ``float(x)`` of a real absence yields NaN: both used to arrive as the
#: same vague "Counterfactual raised" note.
_ABSENT_LITERALS = {"None", "nan", "NaN", "NaT", "<NA>", "NA", "null", "NULL"}


@dataclass
class CounterfactualResult:
    treatment: str
    outcome: str
    individual_id: Optional[str] = None
    factual_value: Optional[float] = None
    counterfactual_value: Optional[float] = None
    effect: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        # JSON boundary: an unmeasured number is written as None, its key kept (FU-06).
        return _null_for_json(self._raw_dict())

    def _raw_dict(self) -> dict:
        # NaN kept on purpose: the causal task handler's ``_ok`` nulls each
        # non-finite number AND names it in ``unmeasured_fields``, which it can
        # only do while the NaN is still there to be found.
        return asdict(self)


def _import_gcm():
    try:
        import networkx as nx  # noqa: F401
        from dowhy import gcm  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "vfairness.operations.causal.counterfactual needs dowhy's gcm module "
            "(plus networkx). It needs dowhy>=0.13 (older releases call a networkx "
            "function networkx has removed), which currently supports "
            "Python <=3.13 only; on Python 3.14 the available dowhy (0.8) has a gcm "
            "that is incompatible with numpy>=1.25. Run this op on a Python 3.13 "
            "worker, or use the graph-based CausalFairnessGraph / counterfactual_fairness() "
            "metric instead, which need no gcm. "
            f"(underlying error: {exc})"
        ) from exc
    return gcm


def _is_absent(value: Any) -> bool:
    """None, a missing-value marker of pandas, or a NaN of any float type."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_)):
        return math.isnan(float(value))
    return False


def _kind(column: pd.Series) -> str:
    """How a training column's values are read: ``number``, ``flag`` or ``level``."""
    if pd.api.types.is_bool_dtype(column):
        return "flag"
    if pd.api.types.is_numeric_dtype(column):
        return "number"
    present = column.dropna()
    if len(present) and all(isinstance(v, (bool, np.bool_)) for v in present):
        return "flag"
    return "level"


#: A numeric column with at most this many distinct values, all whole numbers,
#: is a set of levels (a 0/1 code, a count from 0 to 5, a rating), not a scale.
_MAX_NUMERIC_LEVELS = 10


def _is_continuous(column: pd.Series) -> bool:
    """Whether a numeric training column is a continuous scale or a set of levels.

    A positive rule: continuous when it holds more than ``_MAX_NUMERIC_LEVELS``
    distinct values, or any value that is not a whole number. Otherwise its
    values are levels: a value between two of them (0.5 in a 0/1 column) is no
    value any row held, and the fitted mechanism answering it would be a guess.
    Measured on a labelled set of 16 columns (0/1 codes as int, float and
    int8, counts 0 to 4, ratings 1 to 5, a 3-level dose code; uniform, normal,
    lognormal and exponential draws, ages 18 to 80, prices with cents, a
    0.0/0.5/1.0 dose, a 0 to 100 score, a year column): 16 of 16 read as labelled.
    """
    values = pd.to_numeric(column.dropna(), errors="coerce").to_numpy(dtype=float)
    distinct = np.unique(values[np.isfinite(values)])
    return len(distinct) > _MAX_NUMERIC_LEVELS or bool(np.any(distinct != np.round(distinct)))


def _single(value: Any) -> Any:
    """A one-element array, list, tuple or Series read as its element.

    ``np.array([0.9])`` is one value written as an array: it used to be refused
    as "holds a ndarray, which is not a number" while ``0.9`` was read. Two or
    more elements stay what they are, and are refused by the reader.
    """
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        flat = np.asarray(value, dtype=object).ravel()
        if flat.size == 1:
            element = flat[0]
            return element.item() if isinstance(element, np.generic) else element
    return value


#: The spellings a yes/no column's value is read from. Positive, not a list of
#: refusals: anything else ('maybe', 2, 'no') is no value of such a column.
_FLAG_TEXT = {"true": True, "false": False, "1": True, "0": False}


def _as_flag(value: Any) -> Optional[bool]:
    """The yes/no a value unambiguously stands for, or None when it stands for none."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return {0.0: False, 1.0: True}.get(number) if math.isfinite(number) else None
    if isinstance(value, str):
        return _FLAG_TEXT.get(value.strip().casefold())
    return None


def _read_value(
    column: pd.Series,
    record: Dict[str, Any],
    key: str,
    role: str,
    groups: Optional[Dict[str, int]] = None,
) -> Tuple[Any, List[str]]:
    """Read one value that reaches the structural model, against its training column.

    The one door for the factual record (``role`` "outcome" or "variable") and the
    intervention ("intervention"). Returns the value in the column's own type, and
    no notes; or None and the notes that refuse it, by name.

    THREE ATTEMPTS AT THE SAME CLASS (G2-R2 audit, 2026-12-01). Each fix closed the
    reproduction on one side: a NaN treatment in the record, then text in a
    numeric column. What stayed open was every neighbour: an intervention of -inf
    (Y = 3 sin(6T), effect 0.183, notes []), a yes/no treatment held as 'maybe'
    (effect 0.0, truth 3.01) or as the text 'False' (effect 1.505: a non-empty
    string read as True), a text confounder held as '', 'w' or 'None' (effect 2.40
    or 3.71 where the truth is 1 or 5). The fitted mechanisms answer any value
    they are handed, so the check is by the column, with positive rules: a number
    column takes finite numbers, a yes/no column the spellings of its own values,
    a text column the levels it holds in the training data. ``groups`` are the
    groups of a text treatment, which keep their own sentences.
    """
    kind = _kind(column)
    if role == "outcome" and kind != "flag":
        # An effect is a difference of outcomes, so the outcome is read as a number.
        kind = "number"
    if kind == "number":
        label = "intervention" if role == "intervention" else role
        subject = f"intervention value for '{key}'" if role == "intervention" else None
        where = "" if role == "intervention" else " in the factual record"
        number, reason = _read_number(record, key, label, subject, where)
        if reason is None:
            return number, []
        if role == "intervention":
            return None, [
                reason,
                f"There is no alternative treatment to set '{key}' to, so no counterfactual "
                f"was computed.",
            ]
        if role == "outcome":
            return None, [reason]
        return None, [
            reason,
            f"The factual record carries no value for {[key]}, which the noise of each "
            f"mechanism is recovered from, so no counterfactual was computed.",
        ]

    if key not in record:
        return None, [
            f"The factual record carries no value for the {role} '{key}', so the "
            f"{role} value is not known and no effect is derived from it."
        ]
    value = _single(record[key])
    if _is_absent(value):
        # Before any reading: None is no level and no yes/no, and a NaN would
        # otherwise reach a fitted mechanism as if it were one (G2-R audit).
        if role == "intervention":
            return None, [
                f"The intervention value is {value!r}, so there is no alternative treatment "
                f"to set '{key}' to and no counterfactual was computed."
            ]
        return None, [
            f"The {role} '{key}' is recorded as absent ({value!r}) in the factual "
            f"record, and the noise of each mechanism is recovered from it, so no "
            f"counterfactual was computed."
        ]

    if kind == "flag":
        held = {bool(v) for v in column.dropna()}
        flag = _as_flag(value)
        if flag is not None and flag in held:
            return flag, []
        listing = ", ".join(str(v) for v in sorted(held))
        if role == "intervention":
            return None, [
                f"The intervention value {value!r} does not read as one of the values of "
                f"'{key}' in the training data ({listing}), so there is no such value to set "
                f"it to and no counterfactual was computed."
            ]
        return None, [
            f"The factual record holds {value!r} for '{key}', which does not read as one of "
            f"the values of '{key}' in the training data ({listing}), so no counterfactual "
            f"was computed."
        ]

    # A level: matched as the text it is (or once the spaces around it are
    # trimmed), and handed on as the training column's own value.
    levels = {str(v): v for v in column.dropna().unique()}
    names = groups if groups is not None else levels
    matched = _match_group(names, value)
    if matched is not None:
        return levels.get(matched, matched), []
    if groups is not None and role == "intervention":
        return None, [
            f"The intervention value {value!r} is not one of the groups of '{key}' "
            f"({_listing(groups)}), so there is no such group to set it to and no "
            f"counterfactual was computed."
        ]
    if groups is not None:
        return None, [
            f"The factual record holds {value!r} for '{key}', which is not one of its groups "
            f"({_listing(groups)}), so this individual's group is unknown to the fitted model "
            f"and no counterfactual was computed."
        ]
    if role == "intervention":
        return None, [
            f"The intervention value {value!r} is not one of the levels of '{key}' in the "
            f"training data ({_listing(levels)}), so there is no such level to set it to and "
            f"no counterfactual was computed."
        ]
    return None, [
        f"The factual record holds {value!r} for '{key}', which is not one of the levels of "
        f"'{key}' in the training data ({_listing(levels)}), so the fitted model has no "
        f"mechanism for it and no counterfactual was computed."
    ]


def _support(
    column: pd.Series, value: float, key: str, role: str, shown: Any
) -> Tuple[Optional[str], Optional[str]]:
    """Whether a number the fitted mechanisms are evaluated at lies in their data.

    The one check for every numeric value that is an input to a fitted mechanism:
    the intervention (``role`` "intervention") and each such value of the factual
    record ("variable"). Returns ``(refusal, note)``, at most one of them set.

    ONE VARIABLE OVER (G2-R3 re-audit, 2026-12-01). Only the treatment was
    checked. A confounder held as 5.0 where the training data spans 0 to 1 was
    answered effect -0.764 (truth -1.778) with notes [], and a mediator held as 40
    where it spans -2 to 2 effect 6.69 to 9.19 (truth 6.80), while the same
    extrapolation on the treatment was said. And a 0/1 treatment set to 0.5, a
    value no row held, was answered 1.501 with notes []. Outside the range of
    the column: computed, and said to extrapolate (a straight-line mechanism may
    extend honestly). Inside the range but between the levels of a column that is
    a set of levels (:func:`_is_continuous`): refused, since no row was ever there.
    """
    low, high = float(column.min()), float(column.max())
    if not (low <= value <= high):
        if role == "intervention":
            return None, (
                f"The intervention value {shown!r} lies outside the values of "
                f"'{key}' in the training data ({low:.6g} to {high:.6g}), so this "
                f"counterfactual extrapolates the fitted mechanism beyond the data it was "
                f"fitted on."
            )
        return None, (
            f"The factual value {shown!r} of '{key}' lies outside the "
            f"values of '{key}' in the training data ({low:.6g} to {high:.6g}), so "
            f"this individual's noise is recovered by extrapolating the fitted mechanism "
            f"beyond the data it was fitted on, and the counterfactual rests on that."
        )
    if _is_continuous(column):
        return None, None
    held = np.unique(pd.to_numeric(column, errors="coerce").to_numpy(dtype=float))
    if np.any(np.isclose(held, value, rtol=0.0, atol=1e-12)):
        return None, None
    levels = {str(v): v for v in column.dropna().unique()}
    if role == "intervention":
        return (
            f"The intervention value {shown!r} is not one of the levels of '{key}' in the "
            f"training data ({_listing(levels)}), so there is no such level to set it to and "
            f"no counterfactual was computed."
        ), None
    return (
        f"The factual record holds {shown!r} for '{key}', which is not one of the levels of "
        f"'{key}' in the training data ({_listing(levels)}), so the fitted model has no "
        f"mechanism for it and no counterfactual was computed."
    ), None


def _unmeasured_nodes(labels: Iterable[str], columns: Iterable[Any]) -> Set[str]:
    """The graph's node labels that name no column of the data."""
    return set(labels) - {str(c) for c in columns}


def _read_number(
    record: Dict[str, Any],
    key: str,
    label: str,
    subject: Optional[str] = None,
    where: str = " in the factual record",
) -> Tuple[Optional[float], Optional[str]]:
    """Read one number out of the factual record, or say why there is none.

    Absence has more than one door and they all used to end in the same place.
    ``float(record.get(key, float('nan')))`` turned a MISSING key into NaN and
    published it as ``factual_value``, and ``effect`` was then NaN minus a real
    counterfactual: a number in the field a reader takes for the measurement.
    ``float(None)`` and ``float('')`` instead raised inside the blanket except
    and became "Counterfactual raised: float() argument must be ...", which
    names neither the field nor the individual.

    ``subject`` replaces "<label> '<key>'" where a sentence names the value, and
    ``where`` the place it was read from: the intervention is no field of the
    record.
    """
    subject = subject or f"{label} '{key}'"
    if key not in record:
        return None, (
            f"The factual record carries no value for the {label} '{key}', so the "
            f"{label} value is not known and no effect is derived from it."
        )
    value = _single(record[key])
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None, f"The {subject} is recorded as absent{where}."
    if value is pd.NaT or value is pd.NA:
        return None, f"The {subject} is recorded as absent ({value!r}){where}."
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None, f"The {subject} is blank{where}."
        if text in _ABSENT_LITERALS:
            return None, (
                f"The {subject} holds the literal string {value!r}, which is what "
                f"str() of an absent value prints, not a recorded value."
            )
        try:
            value = float(text)
        except ValueError:
            return None, (
                f"The {subject} holds {value!r}, which is not a number, so no "
                f"numeric {label} value could be read."
            )
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, (f"The {subject} holds a {type(value).__name__}, which is not a number.")
    if not is_measured(number):
        return None, (
            f"The {subject} is {value!r}, which is not a finite number, so it "
            f"carries no measurement."
        )
    return number, None


def compute_counterfactual(
    gml: str,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    factual: Dict[str, Any],
    intervention_value: Any,
    individual_id: Optional[str] = None,
) -> CounterfactualResult:
    """
    Fit a structural causal model from data, then ask the counterfactual
    question for a single individual.

    Parameters
    ----------
    gml : DAG in GML format.
    data : training frame used to fit functional mechanisms.
    treatment, outcome : node labels.
    factual : observed feature dict for the individual (must include all parents).
    intervention_value : the alternative treatment value.
    individual_id : optional pass-through label.

    A treatment stored as text (fewer than half of the cells that hold a value
    read as numbers) is a set of groups: ``intervention_value`` and the record's own value must each
    match a group (exactly, else once the spaces around it are trimmed) or
    nothing is computed, and arrows into the treatment are left out, since it is
    set rather than caused. Every value of the record and the intervention is
    read against its column of ``data`` before anything is fitted, and refused by
    name when it is no value of that column: a numeric column takes finite
    numbers (text such as '2.5' is read as the number it holds, 'inf' and 'nan'
    are refused), a yes/no column takes True, False, 1, 0 and the texts 'true',
    'false', '1', '0' when the training data holds that value, and any other
    column takes the values it holds in the training data, matched as text.
    Values of the record for variables outside the graph are left out. Training
    data with an empty cell in a column of the graph is refused before anything
    is fitted.
    A number outside the values of the training data, as the intervention or as
    the record's value of the treatment or of any other variable that feeds a
    fitted mechanism (a confounder, a mediator), is computed and noted as an
    extrapolation of the fitted mechanism. A number inside that range but between
    the levels of a column that is a set of levels (at most 10 distinct whole
    numbers, such as a 0/1 code) is refused, since no row held it. A one-element
    array or list is read as its element.

    BGL-G02 (2026-09-30). THIS FUNCTION COULD NOT PRODUCE A COUNTERFACTUAL AT
    ALL. It fitted a ``gcm.StructuralCausalModel``, and ``counterfactual_samples``
    with ``observed_data`` has to invert each mechanism to recover the
    individual's noise, which only an ``InvertibleStructuralCausalModel`` can do.
    Measured on nine inputs, healthy and degenerate alike, every one of them
    identical::

        factual_value None, counterfactual_value None, effect None
        notes: ['Counterfactual raised: Since no noise_data is given, this has to
                 be estimated from the given observed_data. This can only be done
                 with InvertibleStructuralCausalModel.']

    It refused honestly, so it never fabricated, but the capability was dead. With
    the invertible model the same call on Y = 3T (factual T=0, Y=0, intervene
    T=1) answers counterfactual_value 2.986 against a true 3.0.
    """
    gcm = _import_gcm()
    import networkx as nx

    out = CounterfactualResult(treatment=treatment, outcome=outcome, individual_id=individual_id)

    try:
        graph = nx.parse_gml(gml)
    except Exception as exc:
        out.notes.append(f"Could not parse the DAG, so nothing was fitted: {exc}")
        return out

    # ABOVE the fit: every branch below needs the two nodes to exist in the
    # graph and in the training frame, and fitting an SCM first only reaches
    # the same refusal through a library traceback.
    labels = {str(n) for n in graph.nodes()}
    for role, name in (("treatment", treatment), ("outcome", outcome)):
        if name not in labels:
            out.notes.append(
                f"The {role} '{name}' is not a node of the DAG "
                f"({sorted(labels)[:8]}), so no counterfactual was computed."
            )
    if isinstance(data, pd.DataFrame):
        for role, name in (("treatment", treatment), ("outcome", outcome)):
            if name not in data.columns:
                out.notes.append(
                    f"The {role} '{name}' is not a column of the training data, so no "
                    f"mechanism could be fitted for it and no counterfactual was computed."
                )
        # Every other variable of the graph needs a column too: the model fits a
        # mechanism for each node. A node with no column (a cause nobody measured,
        # a hidden common cause) failed inside the fit, as "Counterfactual raised:
        # 'socioeconomic_background'", which names no reason. Leaving such a node
        # out of the graph instead would hide the confounding it carries, so the
        # question is refused, naming each one.
        unmeasured = _unmeasured_nodes(labels, data.columns) - {treatment, outcome}
        if unmeasured:
            out.notes.append(
                f"The graph's variable(s) {sorted(unmeasured)} have no column in the training "
                f"data. A what-if from data needs every variable of the graph measured, and "
                f"leaving out an unmeasured cause would hide the confounding it carries, so "
                f"no counterfactual was computed."
            )
        if data.empty:
            out.notes.append("The training data holds no rows, so no mechanism could be fitted.")
    else:
        out.notes.append(
            f"The training data is a {type(data).__name__}, not a DataFrame, so no "
            f"mechanism could be fitted."
        )
    if not isinstance(factual, dict) or not factual:
        out.notes.append(
            "The factual record is empty, so there is no individual to ask the "
            "counterfactual question about."
        )
    if intervention_value is None or (
        isinstance(intervention_value, float) and math.isnan(intervention_value)
    ):
        out.notes.append(
            f"The intervention value is {intervention_value!r}, so there is no alternative "
            f"treatment to set '{treatment}' to and no counterfactual was computed."
        )
    if out.notes:
        return out
    # An empty cell in a column the model fits: the fit raised "Data contains NaN!"
    # into the note (measured with empty 'race' cells in the training data).
    empty = {
        str(c): int(data[c].isna().sum())
        for c in data.columns
        if str(c) in labels and bool(data[c].isna().any())
    }
    if empty:
        listing = ", ".join(f"{c} ({n} of {len(data)} rows)" for c, n in sorted(empty.items()))
        out.notes.append(
            f"The training data holds empty cells in {listing}, and no mechanism can be "
            f"fitted on an empty cell, so no counterfactual was computed."
        )
        return out

    # A treatment the training data never varies. P2 audit, 2026-11-29: with T all
    # 0 in 400 rows, intervening T=1 (or 5, or a text group 'b' beside a column of
    # 'a') returned effect 0.0 with no note. The fitted mechanism has never seen T
    # change, so it ignores T, and 0.0 is a property of the fit, not of the data.
    # The group check below was skipped for the same column (it ran only for two
    # or more groups), so nothing refused it.
    distinct = data[treatment].drop_duplicates()
    if len(distinct) < 2:
        only = distinct.iloc[0]
        only = only.item() if hasattr(only, "item") else only
        out.notes.append(
            f"The treatment '{treatment}' holds the single value {only!r} in "
            f"every row of the training data, so the data never shows '{outcome}' under "
            f"another treatment and no counterfactual was computed: setting it to "
            f"{intervention_value!r} would report whatever the fitted model assumes, not "
            f"a measured effect."
        )
        return out

    # Every value that reaches the fitted mechanisms is read by _read_value,
    # against the training column it belongs to, BEFORE anything is fitted.
    #
    # The outcome first. An unreadable factual outcome is a REFUSAL, not merely a
    # missing effect: this individual's counterfactual is the alternative-
    # treatment prediction plus the noise recovered from their observed outcome,
    # so without that value there is no individual left in the question.
    raw_outcome = factual.get(outcome)
    read_outcome, reasons = _read_value(data[outcome], factual, outcome, "outcome")
    if reasons:
        out.notes.extend(reasons)
        out.notes.append(
            f"No counterfactual was computed: this individual's noise is recovered from "
            f"their observed '{outcome}', and no value for it could be read (see above). "
            f"Without it the answer would be the population prediction for the "
            f"alternative treatment, which is not this individual's counterfactual."
        )
        return out
    factual_value = float(read_outcome)
    out.factual_value = factual_value
    factual = dict(factual)
    factual[outcome] = read_outcome

    # A treatment stored as text is a set of groups, and the question is "what if
    # this person were in another group?". A value that is no group of the
    # training data has no mechanism to be fitted for: DoWhy would answer it
    # anyway, as a group nobody belongs to.
    groups = _groups_for(data, treatment)
    group_counts = groups.counts if groups is not None and len(groups.counts) >= 2 else None
    raw_intervention = intervention_value
    intervention_value, reasons = _read_value(
        data[treatment], {treatment: intervention_value}, treatment, "intervention", group_counts
    )
    if reasons:
        out.notes.extend(reasons)
        return out
    missing_nodes = sorted(labels - set(factual))
    if missing_nodes:
        # Refused before the fit, which only reached the same sentence: the noise
        # of each mechanism is recovered from the record's value of every node.
        out.notes.append(
            f"The factual record carries no value for {missing_nodes}, which the "
            f"noise of each mechanism is recovered from, so no counterfactual was "
            f"computed."
        )
        return out
    for key in list(factual):
        # Only the nodes of the graph reach the model; anything else in the
        # record is neither read nor passed on.
        if key not in labels:
            del factual[key]
            continue
        if key == outcome or key not in data.columns:
            continue
        value, reasons = _read_value(
            data[key], factual, key, "variable", group_counts if key == treatment else None
        )
        if reasons:
            out.notes.extend(reasons)
            return out
        factual[key] = value

    # Outside the values a mechanism was fitted on, the answer is the fitted curve
    # carried past its data: still computed, but said (see _support). The values
    # checked are the intervention and every numeric value of the record that is
    # an input to a fitted mechanism: the treatment (G2 audit, 2026-12-01: a record
    # holding T = 5 with T in {0, 1} was answered effect -42.1, straight-line
    # truth -12, with notes []), and since G2-R3 every confounder and mediator
    # too. All are finite here: the reader refused anything else.
    checks = []
    if _kind(data[treatment]) == "number":
        checks.append((treatment, intervention_value, "intervention", raw_intervention))
    for key in sorted(factual):
        if key == outcome or key not in data.columns or _kind(data[key]) != "number":
            continue
        if key == treatment or graph.out_degree(key) > 0:
            checks.append((key, factual[key], "variable", factual[key]))
    for key, value, role, shown in checks:
        refusal, note = _support(data[key], float(value), key, role, shown)
        if refusal is not None:
            out.notes.append(refusal)
            return out
        if note is not None:
            out.notes.append(note)
    if group_counts is not None:
        causes = list(graph.predecessors(treatment))
        if causes:
            # Set, not caused: the group is the intervention, so its own causes
            # play no part, and a categorical mechanism for it (which has no
            # inverse) would refuse the whole question.
            graph = graph.copy()
            graph.remove_edges_from([(c, treatment) for c in causes])
            out.notes.append(
                f"Arrows into '{treatment}' were left out for this what-if: '{treatment}' is "
                f"set to a group, so what causes it plays no part in this individual's "
                f"counterfactual."
            )

    try:
        scm = gcm.InvertibleStructuralCausalModel(graph)
        gcm.auto.assign_causal_mechanisms(scm, data)
        gcm.fit(scm, data)

        factual_frame = pd.DataFrame([factual])
        if isinstance(raw_outcome, str) and not isinstance(read_outcome, bool):
            out.notes.append(
                f"The factual '{outcome}' arrived as text ({raw_outcome!r}) and was "
                f"read as the number {factual_value}."
            )

        cf_samples = gcm.counterfactual_samples(
            scm,
            {treatment: lambda _x: intervention_value},
            observed_data=factual_frame,
        )
        counterfactual_value = float(cf_samples[outcome].iloc[0])
        out.counterfactual_value = (
            counterfactual_value if is_measured(counterfactual_value) else None
        )
        if out.counterfactual_value is None:
            out.notes.append(
                f"The fitted model returned {counterfactual_value!r} for the counterfactual "
                f"outcome, which is not a finite number, so nothing was measured."
            )
    except AttributeError as exc:
        if "estimate_noise" in str(exc):
            # A categorical mechanism (ClassifierFCM) has no inverse, so the
            # individual's noise cannot be recovered. Reported as the modelling
            # limit it is, rather than as a bare AttributeError.
            out.notes.append(
                "At least one variable on the path is CATEGORICAL, and an additive-noise "
                "inversion does not exist for a categorical mechanism, so this individual's "
                "noise could not be recovered and no counterfactual was computed. Use the "
                "graph-based counterfactual_fairness() metric for categorical outcomes. "
                f"(underlying error: {exc})"
            )
        else:
            out.notes.append(f"Counterfactual raised: {exc}")
        return out
    except Exception as exc:
        out.notes.append(f"Counterfactual raised: {exc}")
        return out

    # is_measured on BOTH, never `is not None` ALONE: the old test was
    # `factual_value is not None and counterfactual_value is not None`, which
    # could not be false, because both fields had just been assigned floats one
    # line above. A NaN factual value therefore published a NaN effect. Both
    # halves are reachable here: either field is None when it was refused, and
    # is_measured is what rejects a non-finite one.
    cf_value = out.counterfactual_value
    factual_measured = out.factual_value
    if (
        cf_value is not None
        and factual_measured is not None
        and is_measured(cf_value)
        and is_measured(factual_measured)
    ):
        out.effect = cf_value - factual_measured
    else:
        out.notes.append(
            "No effect is reported: an effect is the counterfactual outcome minus the "
            "factual one, and one of the two was not measured (see the note above)."
        )

    return out
