"""
Robustness suite via DoWhy refuters.

Runs: placebo treatment, random common cause, data subset, dummy outcome.
A passed test does not prove correctness; it only rules out trivial drivers.
We expose this as a single 'robustness_score' (fraction of tests passed) with
per-test detail so the UI can render a robustness panel without exposing the
underlying library names.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from vfairness._json_boundary import _null_for_json

from ..._triage import is_measured
from ._contrasts import _fit_total, _total_thin
from ._groups import (
    _MIN_GROUP_ROWS,
    _NOTHING,
    _SMALL_GROUP_ROWS,
    _budget_not_tested_sentence,
    _contrast_sentence,
    _contrasts_wrapper_sentence,
    _Groups,
    _groups_for,
    _hidden_route_sentence,
    _keyed,
    _little_information_sentence,
    _named,
    _no_group_rows_sentence,
    _no_reference_rows_reason,
    _quantity_reference_sentence,
    _small_group_sentence,
    _step_sentence,
    _straight_line_sentence,
    _stress_ceiling_reason,
    _stress_unreadable_sentence,
    _thin_not_tested_sentence,
    _thin_support_sentence,
    _too_many_groups_reason,
    _whole_numbers_note,
)
from .mediate import (
    _GROUP_FIELDS,
    MAX_UNREADABLE_SHARE,
    _also_and_split,
    _analysed_rows,
    _AnalysedRows,
    _assumed_notes,
    _constant_treatment_reason,
    _Effects,
    _Held,
    _hidden_nodes,
    _names_text,
    _not_identified_by_graph,
    _number_text,
    _reference_island,
    _settle_backdoor,
    _total_effect_data,
    _total_names,
    _total_reason,
    _without_hidden_columns,
)

#: Seconds after which no further group's stress tests are started in one run:
#: half of the 300 s the task consumer allows a task, so the run that is already
#: going can finish within it. A group is not started either when the longest group
#: run so far would take the tests past it: at 100000 rows one group took about
#: 110 s, so one begun just before 150 s ended near 260 s.
_STRESS_BUDGET_S = 150.0

#: Rows the dataset needs before any refuter is run. The same floor the sibling
#: mediation op applies (``len(frame) < 5``), reused rather than invented.
#:
#: BGL-G02 (2026-09-30). There was NO floor here. Measured on THREE rows of a
#: three-variable DGP (T, Y and one confounder, so the design has as many
#: parameters as rows and the fit is exact by construction)::
#:
#:     base_estimate 0.1563, robustness_score 0.75, warnings []
#:     Placebo treatment PASS, Random common cause PASS, Data subset PASS,
#:     Dummy outcome FAIL
#:
#: A robustness score published for a dataset that cannot support the regression
#: it is scoring, and the data-subset refuter had nothing to subset.
MIN_ROWS_FOR_REFUTATION = 5


@dataclass
class RefutationOutcome:
    test_name: str
    #: ``None`` when the refuter RAN but its result could not be read as a
    #: comparable effect. That is not a failed refutation and it does not enter
    #: the robustness_score denominator, exactly as a crashed refuter does not.
    #: READINESS-6, 2026-09-10.
    passed: Optional[bool]
    observed_effect: Optional[float] = None
    refuted_effect: Optional[float] = None
    p_value: Optional[float] = None
    notes: List[str] = field(default_factory=list)


@dataclass
class RefutationResult:
    treatment: str
    outcome: str
    base_estimate: Optional[float] = None
    outcomes: List[RefutationOutcome] = field(default_factory=list)
    robustness_score: Optional[float] = None
    warnings: List[str] = field(default_factory=list)
    #: A protected attribute stored as text only: the group compared
    #: (``treatment_value``) with the reference group (``control_value``), their
    #: rows, and whether the caller named the reference ("named") or it is the
    #: largest group ("largest").
    treatment_value: Optional[str] = None
    control_value: Optional[str] = None
    n_treatment: Optional[int] = None
    n_control: Optional[int] = None
    reference_source: Optional[str] = None
    #: Three or more groups: one result per group against the reference, largest
    #: first, each stress-tested on its own. The result holding them reports no
    #: estimate of its own.
    contrasts: List["RefutationResult"] = field(default_factory=list)

    def to_dict(self) -> dict:
        # JSON boundary: an unmeasured number is written as None, its key kept (FU-06).
        return _null_for_json(self._raw_dict())

    def _raw_dict(self) -> dict:
        # NaN kept on purpose: the causal task handler's ``_ok`` nulls each
        # non-finite number AND names it in ``unmeasured_fields``, which it can
        # only do while the NaN is still there to be found.
        out: Dict[str, Any] = {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "base_estimate": self.base_estimate,
            "outcomes": [asdict(o) for o in self.outcomes],
            "robustness_score": self.robustness_score,
            "warnings": list(self.warnings),
        }
        # Written only when set, so the result for an attribute that holds
        # numbers has exactly the keys it always had.
        for key in _GROUP_FIELDS:
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.contrasts:
            out["contrasts"] = [c._raw_dict() for c in self.contrasts]
        return out


def _import_dowhy():
    try:
        from dowhy import CausalModel  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "vfairness.operations.causal.refute requires 'dowhy'. "
            "Install with: pip install dowhy networkx"
        ) from exc
    return CausalModel


_REFUTERS = [
    ("Placebo treatment", "placebo_treatment_refuter"),
    ("Random common cause", "random_common_cause"),
    ("Data subset", "data_subset_refuter"),
    ("Dummy outcome", "dummy_outcome_refuter"),
]

#: What each refuter is given beyond its defaults for an attribute that holds
#: numbers: the placebo permutes the attribute's values among the rows. DoWhy 0.14's
#: default placebo for an attribute of decimal numbers is a column of zeros (its
#: DEFAULT_STD_DEV_OF_NORMAL is 0): the fit then has no contrast, and DoWhy's linear
#: regression answered it with the minimum-norm effect 0, which this suite counted
#: as a pass that tested nothing. The groups of a text attribute keep DoWhy's
#: default, a group drawn at random for each row: its permutation fails on a
#: category column under pandas 3 ("Buffer has wrong number of dimensions").
_NUMBER_REFUTER_PARAMS: Dict[str, Dict[str, Any]] = {
    "placebo_treatment_refuter": {"placebo_type": "permute"},
}

# A refuter "passes" when the refuted estimate is close to the original
# null hypothesis for that test. Convention follows DoWhy's docs:
#   placebo / dummy outcome: refuted estimate should be near 0
#   random common cause / subset: refuted estimate should be near the original


#: The two families differ in what their null says, so they get separate
#: tolerances. Both are ``max(relative, ABSOLUTE FLOOR)``, and the floor is what
#: makes them unfailable on small effects: see :func:`_tolerance`.
_NULL_IS_ZERO = {"Placebo treatment", "Dummy outcome"}


def _tolerance(test_name: str, observed: float) -> float:
    """How far the refuted estimate may sit from its null and still pass."""
    if test_name in _NULL_IS_ZERO:
        return max(0.05, 0.1 * abs(observed) + 1e-9)
    return max(0.05 * abs(observed) + 0.05, 0.1)


def _passed(test_name: str, observed: float, refuted: float) -> Optional[bool]:
    """Did this refuter fail to refute the estimate? None when it could not tell.

    READINESS-6, 2026-09-10. THIS SUITE COULD NOT FAIL AT FAIRNESS SCALE, and it
    reported ``robustness_score`` 1.0 for saying so.

    Both tolerances carry an ABSOLUTE floor (0.05, and 0.1 for the near-original
    family). Fairness effects live at 0.01 to 0.05, so the floor routinely
    exceeded the whole effect under test, and a tolerance wider than the effect
    admits every possible outcome. Measured on this repo before the fix, with an
    observed effect of 0.03::

        placebo returns the ENTIRE original effect (0.03)  -> PASS
        data subset makes the effect VANISH (0.00)         -> PASS
        data subset REVERSES the sign (-0.03)              -> PASS

    Each of those is the most complete refutation its test can produce. At an
    observed effect of 0.30 all three correctly FAIL, which is why this was
    invisible: the suite works on large effects and silently stops working on
    exactly the small ones this library exists to measure.

    This is the degenerate-bound defect that :func:`check_threshold` already
    guards for thresholds, in a third costume: **a bound that cannot be breached
    grades nothing.** The answer is the same one, three states rather than two.
    A refuter whose tolerance is wider than the effect gives None, is disclosed,
    and is excluded from the ``robustness_score`` denominator, exactly as a
    refuter that crashed or returned an unreadable result already is. It is not
    a pass, because nothing was tested; and it is not a failure, because the
    refuter did nothing wrong.

    The comparison is ``tolerance > abs(observed)``, strictly. At equality the
    test still grades: it detects a total vanishing or a total reproduction and
    nothing weaker, which is thin but real, and calling it unmeasurable there
    would discard a genuine refutation. That is the over-correction direction and
    it is pinned in the tests.
    """
    if not is_measured(observed) or not is_measured(refuted):
        return None

    tolerance = _tolerance(test_name, observed)

    # The most extreme outcome each family can produce sits |observed| away from
    # its null: the placebo reproducing the whole effect, or the perturbation
    # destroying it. If the tolerance admits even that, no outcome can fail.
    if tolerance > abs(observed):
        return None

    if test_name in _NULL_IS_ZERO:
        return abs(refuted) < tolerance
    return abs(refuted - observed) < tolerance


def run_refutation_suite(
    gml: str,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    *,
    reference_group: Optional[Any] = None,
    mediators: Optional[Sequence[str]] = None,
    latent: Optional[Sequence[str]] = None,
) -> RefutationResult:
    """Stress-test the effect of ``treatment`` on ``outcome`` with four DoWhy refuters.

    The estimate is the decomposition's total effect, from the same fits (see
    ``_contrasts``), and the refuters refit it. A treatment stored as text
    (fewer than half of the cells that hold a value read as numbers) is a set of
    groups, each compared with one reference group: ``reference_group`` when it
    matches a group (exactly, else once the spaces around it are trimmed),
    otherwise the largest group. Two groups give one result in the usual shape,
    which also names the group (``treatment_value``), the reference
    (``control_value``), their rows and ``reference_source``. Three or more
    groups give a result with no estimate of its own whose ``contrasts`` hold
    one such result per group, largest first, each stress-tested on its own; a
    group with fewer than 5 rows, or one reached after 150 s of stress tests, is
    not stress-tested and says so, as is one whose rows the columns held equal
    already tell apart.

    The stress tests rest on the rows the decomposition rests on. A row leaves
    when a cell it needs cannot be used: the treatment (a missing group, or a
    number that cannot be read), the outcome, the backdoor set, an effect
    modifier, and, for each of ``mediators`` (the mediators the decomposition
    is run with), the mediator and the other causes of it and of the outcome
    that the decomposition holds equal (``latent`` names the hidden nodes, as
    for the decomposition: a column of such a node is not used and a note names it,
    and an attribute or outcome named there is refused). The rows left are counted and named, and more than
    20% of all rows left out refuses the stress tests. With one mediator they
    are exactly the decomposition's rows; with several, the rows every route
    can use. A treatment that holds numbers is read as a quantity, as before; a
    reference named for it is not used (a warning says so). A graph with no
    directed path from the treatment to the outcome gets no base estimate and a
    warning saying why, as the decomposition refuses it; an infinite value is an
    unusable cell like an empty one.
    """
    CausalModel = _import_dowhy()
    result = RefutationResult(treatment=treatment, outcome=outcome)

    if data is None or data.empty:
        result.warnings.append("Refutation requires a non-empty dataset.")
        return result

    # ABOVE the base estimate and therefore above all four refuters: they share
    # the precondition "the estimate being refuted is a measurement". A refuter
    # can only ask whether the estimate survives a perturbation, so an estimate
    # that was never identified cannot be rescued by four of them passing.
    if len(data) < MIN_ROWS_FOR_REFUTATION:
        result.warnings.append(
            f"Refused: {len(data)} row(s) is below the {MIN_ROWS_FOR_REFUTATION} this "
            f"module treats as a minimum, so neither the estimate nor its robustness was "
            f"established. The subset refuter has nothing to subset and the regression has "
            f"no residual degrees of freedom to speak of. robustness_score is unavailable."
        )
        return result

    # As the decomposition: a node named hidden is hidden in every fit, and the
    # attribute or the outcome named hidden is refused.
    hidden = _hidden_nodes(latent)
    data, left_out = _without_hidden_columns(data.reset_index(drop=True), hidden)
    for x, role in ((treatment, "attribute"), (outcome, "outcome")):
        if x in hidden:
            result.warnings.extend([left_out] if left_out else [])
            result.warnings.append(_hidden_route_sentence(x, role))
            return result

    # The PREDICATE is the sibling mediation op's, so the two ops cannot drift
    # apart on what "no contrast" means; the sentence is this op's own, because
    # a refutation reader has no proportion_mediated to read about.
    if _constant_treatment_reason(data, treatment, "treatment") is not None:
        result.warnings.extend([left_out] if left_out else [])
        result.warnings.append(_constant_refusal(treatment))
        return result

    context = _Context(
        mediators=[
            str(m)
            for m in (mediators or [])
            if isinstance(m, str) and m.strip() and str(m) not in hidden
        ],
        hidden=hidden,
    )
    asked = _named(reference_group)
    groups = _groups_for(data, treatment, asked)
    if groups is not None and len(groups.counts) >= 2:
        out = _refute_groups(result, CausalModel, gml, data, treatment, outcome, groups, context)
    else:
        if groups is None and asked is not None and treatment in data.columns:
            result.warnings.append(_quantity_reference_sentence(treatment, asked))
        out = _refute_quantity(result, CausalModel, gml, data, treatment, outcome, context)
    if left_out is not None:
        out.warnings.insert(0, left_out)
    return out


def _constant_refusal(treatment: str) -> str:
    return (
        f"Refused: the treatment '{treatment}' takes a single value in every row, so the "
        f"data holds no contrast and the fitted coefficient is the minimum-norm solution "
        f"of a rank-deficient design rather than an effect. No base estimate is reported, "
        f"and nothing was refuted: every refuter compares a perturbed estimate against "
        f"this one. robustness_score is unavailable."
    )


def _no_path_refusal(treatment: str, outcome: str) -> str:
    return (
        f"The graph holds no directed path from '{treatment}' to '{outcome}', so it asserts "
        f"there is no effect to stress-test. No base estimate is reported and nothing was "
        f"refuted, because a zero here would be the graph's, not the data's. "
        f"robustness_score is unavailable."
    )


@dataclass
class _Context:
    """What the stress tests are told about the decomposition they stand beside."""

    mediators: List[str]
    hidden: Set[str]


@dataclass
class _StressRows:
    """The rows the stress tests rest on, and the columns the total-effect fit holds equal."""

    rows: _AnalysedRows
    backdoor: List[str]
    modifiers: List[str]

    @property
    def names(self) -> List[str]:
        return sorted(set(self.backdoor) | set(self.modifiers))

    def held(self) -> List[_Held]:
        return [(c, self.rows.column(c).to_numpy(), self.rows.is_text[c]) for c in self.names]


def _stress_rows(
    CausalModel: Any,
    gml: str,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    context: _Context,
    *,
    text_attribute: bool,
) -> Tuple[Optional[_StressRows], Optional[str]]:
    """The rows (see :func:`run_refutation_suite`), or a refusal.

    (None, None) when the graph cannot be read: every row then goes to DoWhy,
    whose error says why, as before.
    """
    try:
        backdoor, modifiers, no_path, identified = _total_names(
            CausalModel, gml, data, treatment, outcome
        )
    except Exception:
        return None, None
    if no_path:
        # G2 audit (2026-12-01): DoWhy answers a graph with no directed path with
        # the estimate 0.0, which was published as base_estimate (and an E-value of
        # 1.0 from it) on data with a raw gap of 3.44, while the decomposition of
        # the same request refused. A zero the graph asserts is not a measurement.
        return None, _no_path_refusal(treatment, outcome)
    if not identified:
        return None, _not_identified_by_graph(treatment, outcome)
    names = list(backdoor) + list(modifiers)
    columns = {str(c) for c in data.columns}
    for m in context.mediators:
        if m not in columns or m in (treatment, outcome):
            continue
        also, _ = _also_and_split(
            gml, treatment, m, outcome, columns, context.hidden, backdoor=backdoor
        )
        names += [m] + also
    rows = _analysed_rows(data, treatment, outcome, names, text_attribute=text_attribute)
    return _StressRows(rows=rows, backdoor=list(backdoor), modifiers=list(modifiers)), None


def _row_sentences(rows: _AnalysedRows) -> Tuple[List[str], Optional[str]]:
    """The note on the rows left out, and the refusal when too many were."""
    if not rows.unreadable:
        return [], None
    note = _stress_unreadable_sentence(
        rows.listing(), rows.n_dropped, rows.n_before, len(rows.index)
    )
    if rows.n_dropped / rows.n_before > MAX_UNREADABLE_SHARE:
        return [note], _stress_ceiling_reason(
            rows.n_dropped, rows.n_before, ", ".join(sorted(rows.unreadable)), MAX_UNREADABLE_SHARE
        )
    return [note], None


def _refute_quantity(
    result: RefutationResult,
    CausalModel: Any,
    gml: str,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    context: _Context,
) -> RefutationResult:
    """The stress tests of an attribute that holds numbers: one estimate, of one step up.

    Its rows are the decomposition's: a cell of the attribute that does not read
    as a number leaves its row, counted, as an empty cell of another column
    does. Left in, such a cell failed DoWhy's fit ("exog contains inf or nans")
    where the decomposition measured the effect (measured with 90 of 900
    attribute cells empty: a decomposition total of -1.2079 and no base estimate).
    """
    prepared, refusal = _stress_rows(
        CausalModel, gml, data, treatment, outcome, context, text_attribute=False
    )
    if refusal is not None:
        result.warnings.append(refusal)
        return result
    if prepared is None:
        return _refute_into(result, CausalModel, gml, data, treatment, outcome)
    rows = prepared.rows
    notes, ceiling = _row_sentences(rows)
    result.warnings.extend(notes)
    if ceiling is not None:
        result.warnings.append(ceiling)
        return result
    frame = _total_effect_data(data, rows).reset_index(drop=True)
    if _constant_treatment_reason(frame, treatment, "treatment") is not None:
        result.warnings.append(_constant_refusal(treatment))
        return result
    result._analysed_rows = rows.index  # type: ignore[attr-defined]
    whole = _whole_numbers_note(frame[treatment], treatment)
    if whole is not None:
        result.warnings.append(whole)
    T = frame[treatment].to_numpy(dtype=float)
    top, bottom = float(T.max()), float(T.min())
    if len(np.unique(T)) > 2:
        result.warnings.append(_step_sentence(treatment))
    unmeasured = _total_reason(
        _Effects(T[:, None], prepared.held()),
        treatment,
        0,
        T == top,
        _number_text(top),
        _number_text(bottom),
    )
    if unmeasured is not None:
        result.warnings.append(unmeasured)
        return result
    try:
        total = _fit_total(frame, treatment, outcome, prepared.names)
    except Exception:
        total = None  # the base estimate says why
    if total is not None:
        shown = {"lo": _number_text(bottom), "hi": _number_text(top)}
        thin = _total_thin(total, 1.0, 0.0)
        if thin:
            who, names, k = thin[0]
            result.warnings.append(
                _thin_support_sentence(
                    treatment, shown[who], _names_text(names), outcome, k, _NOTHING
                )
            )
            return result
        n_hi, n_lo = int((T == top).sum()), int((T == bottom).sum())
        if len(np.unique(T)) == 2 and min(n_hi, n_lo) < _SMALL_GROUP_ROWS:
            result.warnings.append(
                _small_group_sentence(treatment, shown["hi"], shown["lo"], n_hi, n_lo)
            )
        little = _little(treatment, outcome, _total_thin(total, 1.0, 0.0, _SMALL_GROUP_ROWS), shown)
        if little is not None:
            result.warnings.append(little)
        by_group = total.shared(1.0, 0.0)
        result.warnings.extend(
            _assumed_notes(
                treatment, shown, [(g, outcome, by_group.get(g, [])) for g in ("hi", "lo")]
            )
        )
    result.warnings.append(_straight_line_sentence(f"'{outcome}'"))
    return _refute_into(result, CausalModel, gml, frame, treatment, outcome)


def _little(
    t: str, y: str, entries: Sequence[Tuple[str, List[str], float]], shown: Mapping[str, str]
) -> Optional[str]:
    """The little-information note for a stress-tested base estimate (see the
    decomposition's), from the total effect's thin check read at 30 rows."""
    found = [e for e in entries if e[2] >= _MIN_GROUP_ROWS]
    if not found:
        return None
    who, names, k = min(found, key=lambda e: e[2])
    return _little_information_sentence(t, shown[who], _names_text(names), y, k)


def _refute_groups(
    result: RefutationResult,
    CausalModel: Any,
    gml: str,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    groups: _Groups,
    context: _Context,
) -> RefutationResult:
    """The stress tests of a text attribute, one contrast per group against the reference.

    They rest on the decomposition's rows (see :func:`run_refutation_suite`),
    every column coded as the decomposition codes it, and each contrast's base
    estimate is the decomposition's total effect. Left in, an empty cell of a
    text column was one more value of it, and in an effect modifier a value that
    only the empty cell's group holds, so every other group was refused
    (measured on 900 rows with two empty 'education' cells in 'White' rows: all
    four contrasts refused, where the decomposition, which leaves those rows
    out, measured them). A row with no group is counted with the rest: left out
    of the count, 250 of 1000 rows with no group were refused by the
    decomposition's ceiling and stress-tested here.
    """
    too_many = _too_many_groups_reason(groups)
    if too_many is not None:
        result.warnings.append(too_many)
        return result
    head: List[str] = []
    sentence = groups.reference_sentence()
    if sentence is not None:
        head.append(sentence)
    r = groups.reference
    counts = dict(groups.counts)
    unmeasured: Dict[str, List[str]] = {}
    assumed: Dict[str, List[str]] = {}
    little: Dict[str, str] = {}
    modifiers: Optional[List[str]] = None
    prepared, refusal = _stress_rows(
        CausalModel, gml, data, treatment, outcome, context, text_attribute=True
    )
    if refusal is not None:
        result.warnings.extend(head)
        result.warnings.append(refusal)
        return result
    if prepared is None:
        # The graph cannot be read: every row with a group goes to DoWhy, whose
        # error then says why, as before.
        rows = data[data[treatment].notna().to_numpy()].reset_index(drop=True)
        kdata, keys = _keyed(rows, treatment, groups, counts)
    else:
        notes, ceiling = _row_sentences(prepared.rows)
        head.extend(notes)
        if ceiling is not None:
            result.warnings.extend(head)
            result.warnings.append(ceiling)
            return result
        frame = _total_effect_data(data, prepared.rows)
        labels = frame[treatment].astype(str).to_numpy()
        counts = {str(k): int(v) for k, v in pd.Series(labels).value_counts().items()}
        if r not in counts:
            result.warnings.extend(head)
            result.warnings.append(_no_reference_rows_reason(treatment, r))
            return result
        kdata, keys = _keyed(frame, treatment, groups, counts)
        result._analysed_rows = prepared.rows.index  # type: ignore[attr-defined]
        modifiers = list(prepared.modifiers)
        compared = [g for g in groups.others if g in counts]
        if compared:
            D = np.column_stack([(labels == g).astype(float) for g in compared])
            effects = _Effects(D, prepared.held())
            island = _reference_island(prepared.held(), treatment, r, labels)
            for j, g in enumerate(compared):
                why = _total_reason(effects, treatment, j, labels == g, repr(g), repr(r))
                if why is not None:
                    unmeasured[g] = [why] + ([] if island is None else [island])
            try:
                total = _fit_total(kdata, treatment, outcome, prepared.names)
            except Exception:
                total = None  # the base estimate says why
            if total is not None:
                shown = {g: repr(g) for g in counts}
                by_label = {keys[x]: repr(x) for x in counts}
                for g in compared:
                    thin = _total_thin(total, keys[g], keys[r])
                    if g not in unmeasured and thin:
                        who, names, k = thin[0]
                        unmeasured[g] = [
                            _thin_support_sentence(
                                treatment, by_label[who], _names_text(names), outcome, k, _NOTHING
                            )
                        ]
                    note = _little(
                        treatment,
                        outcome,
                        _total_thin(total, keys[g], keys[r], _SMALL_GROUP_ROWS),
                        by_label,
                    )
                    if note is not None:
                        little[g] = note
                    by_key = total.shared(keys[g], keys[r])
                    assumed[g] = _assumed_notes(
                        treatment, shown, [(x, outcome, by_key.get(keys[x], [])) for x in (g, r)]
                    )
    n_r = counts[r]
    started = time.monotonic()
    spent: List[float] = []

    def one(g: str) -> RefutationResult:
        n_g = counts.get(g, 0)
        contrast = RefutationResult(
            treatment=treatment,
            outcome=outcome,
            treatment_value=g,
            control_value=r,
            n_treatment=n_g,
            n_control=n_r,
            reference_source=groups.source,
        )
        # The rows the E-value of the contrast reads its baseline risk and spread from.
        contrast._analysed_rows = getattr(result, "_analysed_rows", None)  # type: ignore[attr-defined]
        if n_g == 0:
            contrast.warnings.append(_no_group_rows_sentence(treatment, g, r))
            return contrast
        if min(n_g, n_r) < _MIN_GROUP_ROWS:
            contrast.warnings.append(_thin_not_tested_sentence(treatment, g, r, n_g, n_r))
            return contrast
        if g in unmeasured:
            contrast.warnings.extend(unmeasured[g])
            return contrast
        elapsed = time.monotonic() - started
        if elapsed > _STRESS_BUDGET_S or (spent and elapsed + max(spent) > _STRESS_BUDGET_S):
            contrast.warnings.append(_budget_not_tested_sentence(treatment, g, _STRESS_BUDGET_S))
            return contrast
        contrast.warnings.append(_contrast_sentence(treatment, g, r, n_g, n_r))
        if min(n_g, n_r) < _SMALL_GROUP_ROWS:
            contrast.warnings.append(_small_group_sentence(treatment, repr(g), repr(r), n_g, n_r))
        if g in little:
            contrast.warnings.append(little[g])
        contrast.warnings.extend(assumed.get(g, []))
        contrast.warnings.append(_straight_line_sentence(f"'{outcome}'"))
        begun = time.monotonic()
        try:
            return _refute_into(
                contrast,
                CausalModel,
                gml,
                kdata,
                treatment,
                outcome,
                treatment_value=keys[g],
                control_value=keys[r],
                effect_modifiers=modifiers,
            )
        finally:
            spent.append(time.monotonic() - begun)

    if len(groups.counts) == 2:
        (g,) = groups.others
        single = one(g)
        single.warnings = head + single.warnings
        return single
    result.control_value = r
    result.n_control = n_r
    result.reference_source = groups.source
    result.warnings.append(_contrasts_wrapper_sentence(treatment, len(groups.counts), r))
    result.warnings.extend(head)
    result.contrasts = [one(g) for g in groups.others]
    return result


#: DoWhy's name for the estimator with the library's fits (see ``_estimator``): an
#: estimator outside DoWhy is named by its module path after "backdoor.".
_ESTIMATOR_METHOD = "backdoor.vfairness.operations.causal._estimator._PerGroupEstimator"


def _refute_into(
    result: RefutationResult,
    CausalModel: Any,
    gml: str,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    *,
    treatment_value: Optional[str] = None,
    control_value: Optional[str] = None,
    effect_modifiers: Optional[List[str]] = None,
) -> RefutationResult:
    """The base estimate, the four refuters and the score, written into ``result``.

    Called without a treatment value it is the estimate of an attribute that
    holds numbers, one step up averaged over the rows, holding DoWhy's effect modifiers
    equal. With one it is the contrast of two category keys, holding
    ``effect_modifiers`` equal. Either way the estimate is the decomposition's
    total effect on the same rows (see ``_contrasts``), with the backdoor set
    held equal too, and the refuters refit it the same way.
    """
    contrast: Dict[str, Any] = {}
    if treatment_value is not None:
        contrast = {"treatment_value": treatment_value, "control_value": control_value}
        if effect_modifiers is not None:
            contrast["effect_modifiers"] = list(effect_modifiers)
    try:
        model = CausalModel(data=data, treatment=treatment, outcome=outcome, graph=gml)
        estimand = model.identify_effect(proceed_when_unidentifiable=True)
        _settle_backdoor(model, estimand)
        estimands = getattr(estimand, "estimands", None)
        if (
            isinstance(estimands, dict)
            and not getattr(estimand, "no_directed_path", False)
            and estimands.get("backdoor") is None
        ):
            # DoWhy's estimate is then None, and float(None) raised "float() argument
            # must be a string or a real number, not 'NoneType'" into the warning.
            result.warnings.append(_not_identified_by_graph(treatment, outcome))
            return result
        base = model.estimate_effect(estimand, method_name=_ESTIMATOR_METHOD, **contrast)
        observed = float(getattr(base, "value", float("nan")))
    except Exception as exc:
        result.warnings.append(f"Could not establish base estimate: {exc}")
        return result

    if not is_measured(observed):
        # Not published as base_estimate: a NaN there reads as an estimate in
        # every consumer that formats it, and it also makes the envelope
        # json.dumps writes non-compliant JSON.
        result.warnings.append(
            f"Could not establish base estimate: the estimator returned {observed!r}, "
            f"which is not a finite number, so there is nothing to refute and "
            f"robustness_score is unavailable."
        )
        return result
    result.base_estimate = observed

    params = _NUMBER_REFUTER_PARAMS if treatment_value is None else {}
    passes = 0
    attempted = 0
    for label, method in _REFUTERS:
        # Starts at None, not False. READINESS-6: the crash path below and the
        # unreadable-result path both leave this at its initial value, and both
        # are already excluded from the robustness_score denominator on the
        # stated grounds that a refuter which gave no evidence is not evidence
        # against the estimate. `passed=False` said the opposite to every
        # consumer reading the outcome itself.
        out = RefutationOutcome(test_name=label, passed=None)
        try:
            ref = model.refute_estimate(
                estimand, base, method_name=method, **params.get(method, {})
            )
            out.observed_effect = observed

            # READINESS-6, 2026-09-10. `refute_estimate` returns a LIST for some
            # refuters, one CausalRefutation per simulation, and a list has no
            # `new_effect`, so `getattr(ref, "new_effect", nan)` returned the
            # DEFAULT. The refuter ran fine and its answer was discarded.
            #
            # Measured that day on 600 rows, dowhy 0.14, the dummy-outcome
            # refuter: the list held one CausalRefutation with
            # new_effect=0.00124 and p_value=0.94, which PASSES this suite's own
            # rule against an observed effect of -0.019. It was recorded
            # passed=False, and because `attempted` had already been
            # incremented, that permanent failure sat in the denominator:
            # robustness_score 0.75 where the three readable refuters all
            # passed. This test could never have passed, on any data.
            #
            # A refuter whose result cannot be read is now treated exactly like
            # one that CRASHED, which this function already handles correctly:
            # unavailable, disclosed, and out of the denominator. Counting it as
            # a failed refutation would be evidence against the estimate that
            # nobody gathered.
            candidates = list(ref) if isinstance(ref, (list, tuple)) else [ref]
            effects = []
            p_values = []
            for item in candidates:
                raw = getattr(item, "new_effect", None)
                try:
                    value = float(raw)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    effects.append(value)
                outcome_dict = getattr(item, "refutation_result", None)
                if isinstance(outcome_dict, dict) and "p_value" in outcome_dict:
                    try:
                        p_values.append(float(outcome_dict["p_value"]))
                    except (TypeError, ValueError):
                        pass

            if not effects:
                out.notes.append(
                    f"Ran, but no comparable effect could be read from its result "
                    f"(type {type(ref).__name__})."
                )
                out.notes.append(
                    "Unavailable: excluded from the robustness_score denominator. "
                    "This is NOT a failed refutation; nothing was measured."
                )
                result.outcomes.append(out)
                continue

            refuted = sum(effects) / len(effects)
            out.refuted_effect = refuted
            out.p_value = p_values[0] if p_values else None
            if len(effects) > 1:
                out.notes.append(
                    f"Averaged over {len(effects)} simulations returned by this refuter."
                )

            out.passed = _passed(label, observed, refuted)
            if out.passed is None:
                # READINESS-6: the refuter RAN and produced a readable number,
                # but its tolerance is wider than the effect under test, so no
                # outcome it could have produced would have failed. Same
                # disposition as a crash or an unreadable result: disclosed, and
                # out of the denominator. `attempted` is deliberately NOT
                # incremented, because incrementing it before the verdict is
                # what let a test that could never pass sit in the denominator.
                tolerance = _tolerance(label, observed)
                out.notes.append(
                    f"Could not check: this test's tolerance ({tolerance:.4g}) is wider "
                    f"than the effect under test ({abs(observed):.4g}), so no outcome "
                    f"would have failed it. Not a pass; nothing was graded."
                )
                out.notes.append("Unavailable: excluded from the robustness_score denominator.")
                result.outcomes.append(out)
                continue

            attempted += 1
            if out.passed:
                passes += 1
        except Exception as exc:
            # A refuter that CRASHES gave no evidence against the estimate;
            # counting it as a failed refutation would penalize the score
            # for an environment/library problem. It is disclosed as
            # unavailable and excluded from the denominator instead.
            out.notes.append(f"Refuter raised: {exc}")
            out.notes.append(
                "Unavailable: this refuter could not run, so it is "
                "excluded from the robustness_score denominator (it is "
                "not evidence against the estimate)."
            )
        result.outcomes.append(out)

    if attempted:
        result.robustness_score = passes / attempted
        if attempted < len(result.outcomes):
            result.warnings.append(
                f"{len(result.outcomes) - attempted} of "
                f"{len(result.outcomes)} refuters could not run and were "
                "excluded from the robustness_score denominator."
            )
    else:
        result.warnings.append("No refuter could run; robustness_score is unavailable.")

    return result
