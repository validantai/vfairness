"""
Natural direct (NDE) and natural indirect (NIE) effect decomposition via DoWhy.

Wraps DoWhy's mediation analysis to split a total effect into:
    * direct effect of treatment on outcome holding mediator at its natural level
    * indirect effect transmitted through the mediator

This is the canonical fairness-mediation question:
"How much of the disparity is direct discrimination vs. discrimination passing
through M?"
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np
import pandas as pd

from vfairness._json_boundary import _null_for_json

from ._contrasts import _fit_direct, _fit_total, _total_thin
from ._groups import (
    _LISTED,
    _MIN_GROUP_ROWS,
    _NOTHING,
    _ONLY_DIRECT,
    _ONLY_TOTAL,
    _SMALL_GROUP_ROWS,
    _contrast_sentence,
    _each_row_direct_sentence,
    _Groups,
    _groups_for,
    _hidden_columns_sentence,
    _hidden_route_sentence,
    _keyed,
    _little_information_sentence,
    _mediator_unknown_sentence,
    _named,
    _no_group_rows_sentence,
    _no_reference_rows_reason,
    _not_identified_sentence,
    _quantity_reference_sentence,
    _reference_direct_sentence,
    _reference_island_sentence,
    _shared_slope_sentence,
    _small_group_sentence,
    _split_not_identified_sentence,
    _step_sentence,
    _straight_line_sentence,
    _thin_not_measured_sentence,
    _thin_support_sentence,
    _too_many_groups_reason,
    _total_not_identified_sentence,
    _whole_numbers_note,
)

#: Fields only a contrast of a protected attribute stored as text carries. They
#: are left out of ``to_dict`` while unset, so the result for an attribute that
#: holds numbers has exactly the keys it always had.
_GROUP_FIELDS = (
    "treatment_value",
    "control_value",
    "n_treatment",
    "n_control",
    "reference_source",
)


@dataclass
class MediationDecomposition:
    treatment: str
    outcome: str
    mediator: str
    total_effect: Optional[float] = None
    natural_direct_effect: Optional[float] = None
    natural_indirect_effect: Optional[float] = None
    proportion_mediated: Optional[float] = None
    notes: List[str] = field(default_factory=list)
    #: A protected attribute stored as text only: the group compared
    #: (``treatment_value``) with the reference group (``control_value``), the
    #: rows of each in the analysis, and whether the caller named the reference
    #: ("named") or it is the largest group ("largest").
    treatment_value: Optional[str] = None
    control_value: Optional[str] = None
    n_treatment: Optional[int] = None
    n_control: Optional[int] = None
    reference_source: Optional[str] = None


def _decomposition_dict(dec: MediationDecomposition) -> dict:
    out = asdict(dec)
    for key in _GROUP_FIELDS:
        if out.get(key) is None:
            out.pop(key, None)
    return out


@dataclass
class MediationResult:
    decompositions: List[MediationDecomposition] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        # JSON boundary: an unmeasured number is written as None, its key kept (FU-06).
        return _null_for_json(self._raw_dict())

    def _raw_dict(self) -> dict:
        # NaN kept on purpose: the causal task handler's ``_ok`` nulls each
        # non-finite number AND names it in ``unmeasured_fields``, which it can
        # only do while the NaN is still there to be found.
        return {
            "decompositions": [_decomposition_dict(d) for d in self.decompositions],
            "warnings": list(self.warnings),
            "direct_effect_method": _DIRECT_EFFECT_METHOD,
        }


def _import_dowhy():
    try:
        from dowhy import CausalModel  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "vfairness.operations.causal.mediate requires 'dowhy'. "
            "Install with: pip install dowhy networkx"
        ) from exc
    return CausalModel


#: Share of rows whose mediator / treatment / outcome value cannot be read
#: above which the triple is REFUSED rather than estimated on the readable
#: rows. Complete-case analysis on a small remainder is not a measurement of
#: the population, and the direction of the bias is unknowable from the data
#: that could be read.
MAX_UNREADABLE_SHARE = 0.20


def _constant_treatment_reason(data: pd.DataFrame, column: str, label: str) -> Optional[str]:
    """Why this column cannot support a contrast, or None if it can.

    BGL-S2 (2026-09-16): a treatment that never varies gives a rank-deficient
    design, and ``LinearRegression`` answers a rank-deficient system with the
    MINIMUM-NORM solution: coefficient 0.0. That 0.0 was reported as
    ``natural_direct_effect``, which made ``natural_indirect_effect`` equal to
    the whole total effect and ``proportion_mediated`` exactly 1.0, "every
    bit of the disparity passes through the mediator", from data that
    contains no comparison at all. Measured 2026-09-16 with a constant
    treatment: total=1.8718, nde=0.0, nie=1.8718, prop_mediated=1.0,
    notes=[], warnings=[]. Counted on the RAW values, never on a fitted
    statistic, because an accumulated statistic is not reliably exactly zero.

    BGL-S2b (2026-09-17): the same guard now covers the MEDIATOR, which was
    unguarded while the treatment was refused, from the identical rank-deficient
    mechanism. A constant mediator is collinear with the intercept, so the
    treatment coefficient absorbs the whole total effect. Measured with M = 1.0
    in every row: total=7.0757, nde=7.0757, nie=-5.3e-15,
    proportion_mediated=-7.5e-16, notes=[], warnings=[] - "none of the disparity
    is mediated", from a mediator carrying no information at all. A mediator
    recorded as 'unknown' in every row reaches production through exactly this
    path, because factorize codes one label as the constant 0.
    """
    if column not in data.columns:
        return None
    n_distinct = int(data[column].nunique(dropna=True))
    if n_distinct >= 2:
        return None
    if n_distinct == 0:
        return (
            f"Refused: {label} '{column}' has no usable value in any row, so there is "
            f"no contrast to decompose. Reporting nothing measured rather than the "
            f"minimum-norm coefficient 0.0, which would read as 'no direct effect'."
        )
    if label.startswith("mediator"):
        consequence = (
            "A constant mediator is collinear with the intercept, so the treatment "
            "coefficient absorbs the WHOLE total effect and the fit answers nde = "
            "total, nie = 0, proportion_mediated = 0, i.e. 'none of the disparity "
            "is mediated', from a mediator that carries nothing."
        )
    else:
        consequence = (
            "A constant treatment makes the design rank deficient and the fitted "
            "coefficient is the minimum-norm 0.0, which would be reported as 'no "
            "direct effect' and as proportion_mediated 1.0."
        )
    return (
        f"Refused: {label} '{column}' takes a single value in every row, so there is "
        f"no contrast to decompose. {consequence} Nothing was measured here."
    )


#: Rows that must differ from a column's most common value before the contrast
#: is treated as supported by the data. Same floor as the whole-frame minimum
#: this module already applies (``len(frame) < 5``), reused rather than invented.
MIN_ROWS_OFF_MODE = 5


def _thin_contrast_note(data: pd.DataFrame, column: str, label: str) -> Optional[str]:
    """Disclose a contrast carried by almost no rows, or None when it is fine.

    BGL-S2b (2026-09-17): ``nunique >= 2`` is satisfied by a SINGLE
    distinguishing row, and the refusal above therefore passes a column that
    supports no contrast worth the name. Measured on 399 rows at T=1 and one at
    T=0: total=-1.5989, nde=0.4982, prop=1.3116, notes=[] - a decomposition of
    a disparity estimated from one row, presented with nothing said about it.

    Counted as rows OFF the modal value rather than as the rarest level's size,
    so a continuous column (every value distinct, every count 1) is silent: what
    matters is how many rows disagree with the majority, not how finely the
    values are spread. This DISCLOSES; it does not refuse, because a small cell
    is still a measurement and the caller may know it is enough.
    """
    if column not in data.columns:
        return None
    counts = data[column].value_counts(dropna=True)
    if len(counts) < 2:
        return None
    n_used = int(counts.sum())
    n_off_mode = n_used - int(counts.iloc[0])
    if n_off_mode >= MIN_ROWS_OFF_MODE:
        return None
    mode = counts.index[0]
    mode = mode.item() if hasattr(mode, "item") else mode
    return (
        f"Thin contrast: only {n_off_mode} of {n_used} row(s) differ from the modal "
        f"value of {label} '{column}' ({mode!r}), below the {MIN_ROWS_OFF_MODE} "
        f"this module treats as a minimum elsewhere. The split below rests on those "
        f"{n_off_mode} row(s)."
    )


def decompose_mediation(
    gml: str,
    data: pd.DataFrame,
    treatments: Sequence[str],
    outcomes: Sequence[str],
    mediators: Iterable[str],
    *,
    reference_groups: Optional[Mapping[str, Any]] = None,
    latent: Optional[Iterable[str]] = None,
) -> MediationResult:
    """
    For each (treatment, mediator, outcome) triple, return the NDE/NIE split.

    A protected attribute stored as text (fewer than half of the cells that hold
    a value read as numbers) is a set of groups. Each group is compared with one reference group:
    the value ``reference_groups`` names for that attribute when it matches a
    group (exactly, else once the spaces around it are trimmed), otherwise the
    largest group. Each triple then gives one decomposition per compared group,
    largest first, carrying ``treatment_value`` (the group), ``control_value``
    (the reference), their rows in the analysis and ``reference_source``. Every
    effect is the difference in the outcome between the two groups. A missing
    attribute cell belongs to no group and is counted with the other unreadable
    values. An attribute that holds numbers is read as a quantity, as before,
    and a reference named for it is not used (a warning says so).

    Every effect comes from least-squares fits of the outcome within each group,
    averaged over every analysed row (see ``_contrasts``): the total effect of a
    group holds equal the backdoor set and every measured parent (or further
    cause) of the outcome that the attribute does not cause, and the stress tests
    give the same number. Because no fit depends on the reference, a contrast
    re-expresses exactly across references. The direct effect holds equal the
    mediator, the backdoor set and every measured parent of the mediator or of
    the outcome that the attribute does not cause (a note lists those beyond the
    backdoor set), lets the mediator act differently in each group, and sets the
    mediator to its mean in the reference group (VanderWeele's regression
    approach with an interaction of the attribute and the mediator); a text
    column enters those fits as one 0/1 column per value but the commonest. A
    group whose rows cannot show how a column acts within it takes that from
    every group together, and the contrast says so. When a cause of both the
    mediator and the outcome is caused by the attribute (directly, or one that
    reaches the mediator through other nodes and the outcome other than through
    the mediator), or is hidden (named in ``latent``, or with no column in
    ``data``, also one that reaches them through other nodes), or another path
    between them stays open with the variables held equal and with any measured
    cause of either that the attribute does not cause (such a cause that closes
    every path is held equal too), the direct and the
    indirect effect cannot be told apart: only the total effect is reported, with
    a note saying why. A node named in ``latent`` is hidden in every fit: a column of
    that name in ``data`` is not used, for the total effect as for the split (a total
    effect it confounds is not identified either), and a note names each column left
    out; a route whose attribute, mediator or outcome is named in ``latent`` is
    refused, with a sentence saying so. The total and the direct
    effect rest on the same rows, and a cell that cannot be used in any column
    the route uses is counted against the ceiling on unreadable rows. A contrast
    whose group (or reference) has fewer than 5 rows is not measured, as the
    stress tests do not stress-test it. A contrast whose group the columns held
    equal already tell apart carries no numbers and a note naming the columns
    and the values its group holds there, as does one whose slopes taken from every
    group give it the information of fewer than 5 rows (one of fewer than 30 says
    how little it rests on); one whose direct (or total)
    effect alone cannot be told apart keeps the other effect, and a note says why. An
    attribute that holds numbers is read as a quantity: each effect is the change
    for one step up, averaged over the rows, and an attribute of only a few whole
    numbers gets a note that they may be codes for groups. A route whose mediator
    the graph does not place on a directed path from the attribute to the outcome
    reports only the total effect, with a note; an infinite value is an unusable
    cell like an empty one; and an empty list of attributes, outcomes or mediators
    returns no decomposition and a warning saying nothing was asked.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. An independent
    check has argued with that judgement and upheld it. The pin was sabotage-
    checked: it was shown to go red when the defect is reintroduced, so it can fail.
    This does NOT establish that its statistics are accurate, nor that the pin
    covers every scenario.

    Ledger row: decompose_mediation. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    CausalModel = _import_dowhy()
    result = MediationResult()

    if data is None or data.empty:
        result.warnings.append("Mediation requires a non-empty dataset.")
        return result

    named = _named_references(reference_groups)
    hidden = _hidden_nodes(latent)
    treatments, outcomes, mediators = list(treatments), list(outcomes), list(mediators)
    # G2 audit (2026-12-01): an empty list returned an empty result with no warning,
    # which reads as an analysis that found nothing. Nothing was asked.
    if not treatments or not outcomes:
        result.warnings.append(
            "No treatments or no outcomes provided, so there is no route to decompose and "
            "nothing was decomposed."
        )
        return result
    if not mediators:
        result.warnings.append(
            "No mediators provided, so there is no route through a mediator to decompose "
            "and nothing was decomposed."
        )
        return result
    data, left_out = _without_hidden_columns(data, hidden)
    for t in treatments:
        refused: List[Tuple[str, str, str]] = []
        for y in outcomes:
            for m in mediators:
                roles = ((t, "attribute"), (m, "mediator"), (y, "outcome"))
                named_hidden = [w for w in roles if w[0] in hidden]
                if named_hidden:
                    refused.append((y, m, _hidden_route_sentence(*named_hidden[0])))
        ys = [y for y in outcomes if y not in hidden]
        ms = [m for m in mediators if m not in hidden]
        if t not in hidden and ys and ms:
            groups = _groups_for(data, t, named.get(t))
            if groups is not None and len(groups.counts) >= 2:
                _decompose_text_attribute(CausalModel, gml, data, t, ys, ms, groups, result, hidden)
            else:
                if groups is None and t in data.columns and t in named:
                    result.warnings.append(_quantity_reference_sentence(t, named[t]))
                for y in ys:
                    for m in ms:
                        result.decompositions.append(
                            _decompose_quantity(CausalModel, gml, data, t, y, m, result, hidden)
                        )
        for y, m, sentence in refused:
            result.decompositions.append(
                MediationDecomposition(treatment=t, outcome=y, mediator=m, notes=[sentence])
            )
            result.warnings.append(f"{t} -> {m} -> {y}: {sentence}")
    if left_out is not None:
        for dec in result.decompositions:
            dec.notes.insert(0, left_out)
        result.warnings.insert(0, left_out)

    return result


# One route: an (attribute, mediator, outcome) triple.

#: Written into every result, so a result computed before can be told apart.
#: "backdoor_and_mediator_outcome_causes" (20 Nov 2026): the direct effect also
#: held equal the causes of the mediator and of the outcome that the attribute
#: does not cause. Since this value, every effect comes from one least-squares
#: fit per group (or, for an attribute of three numbers or more, a fit with the
#: attribute times each covariate), and the direct effect lets the mediator act
#: differently in each group.
_DIRECT_EFFECT_METHOD = "per_group_fits_with_mediator_interaction"


def _named_references(reference_groups: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """GML label to the named reference group, as text; blank and absent names dropped."""
    if not isinstance(reference_groups, Mapping):
        return {}
    out: Dict[str, str] = {}
    for key, value in reference_groups.items():
        text = _named(value)
        if text is not None:
            out[str(key)] = text
    return out


def _without_hidden_columns(
    data: pd.DataFrame, hidden: Set[str]
) -> Tuple[pd.DataFrame, Optional[str]]:
    """``data`` without the columns of nodes named hidden, and the note that names them
    (None when there are none): such a node is hidden in every fit. Held equal in the
    total effect and hidden for the split, a confounder Z named hidden with a column
    gave a total effect of -1.2869, as measured, beside a split refused for a hidden
    common cause; a route whose own attribute, mediator or outcome is named hidden is
    refused before (:func:`_hidden_route_sentence`)."""
    unused = [c for c in data.columns if str(c) in hidden]
    if not unused:
        return data, None
    note = _hidden_columns_sentence(_names_text(sorted(str(c) for c in unused)))
    return data.drop(columns=unused), note


def _hidden_nodes(latent: Optional[Iterable[str]]) -> Set[str]:
    """The graph nodes the caller says are hidden (not measured), as text."""
    if latent is None:
        return set()
    if isinstance(latent, str):
        return {latent} if latent.strip() else set()
    return {str(n) for n in latent if isinstance(n, str) and n.strip()}


def _decompose_text_attribute(
    CausalModel: Any,
    gml: str,
    data: pd.DataFrame,
    t: str,
    outcomes: Sequence[str],
    mediators: Iterable[str],
    groups: _Groups,
    result: MediationResult,
    hidden: Set[str],
) -> None:
    """Every (outcome, mediator) route of one text attribute, appended to ``result``."""
    too_many = _too_many_groups_reason(groups)
    if too_many is None:
        sentence = groups.reference_sentence()
        if sentence is not None:
            result.warnings.append(sentence)
    for y in outcomes:
        for m in mediators:
            if too_many is not None:
                result.decompositions.append(
                    MediationDecomposition(treatment=t, outcome=y, mediator=m, notes=[too_many])
                )
                result.warnings.append(f"{t} -> {m} -> {y}: {too_many}")
                continue
            result.decompositions.extend(
                _decompose_groups(CausalModel, gml, data, t, y, m, groups, result, hidden)
            )


def _caused_sentence(c: str, t: str, m: str, y: str) -> str:
    return (
        f"The direct and indirect split is not identified: '{c}' causes both '{m}' "
        f"and '{y}' and is itself caused by '{t}', so no adjustment separates the "
        f"direct effect from the indirect one. Only the total effect is reported."
    )


def _open_path_sentence(m: str, y: str) -> str:
    return (
        f"The direct and indirect split is not identified: a path between '{m}' and '{y}' "
        f"through their causes stays open with the variables held equal, so no adjustment "
        f"separates the direct effect from the indirect one. Only the total effect is reported."
    )


def _fewest_extra(
    graph: Any, cut: Any, t: str, m: str, y: str, held: Set[str], extra: Set[str]
) -> Set[str]:
    """The extra variables the split must hold besides ``held``: ``extra`` (which, with
    ``held``, separates the mediator and the outcome) reduced to a minimal set.

    Each is dropped, in a fixed order, while what is left still separates them in the
    graph without the arrows out of the mediator, and still leaves the attribute
    separated from the outcome (without the arrows out of the attribute and into the
    mediator) and from the mediator (without the arrows out of the attribute), the
    other two conditions of the mediation formula (Pearl 2001). Variables that do not
    reach the outcome are tried first, then the rest, each group in name order. All
    the ancestors held, an instrument Q of race cost the direct effect precision: an
    sd of 0.0719 over 100 seeds, against 0.0538 holding the one variable N needed."""
    import networkx as nx

    no_t = graph.copy()
    no_t.remove_edges_from(list(graph.out_edges(t)))
    no_tm = no_t.copy()
    no_tm.remove_edges_from(list(graph.in_edges(m)))
    toward_y = {str(a) for a in nx.ancestors(cut, y)}

    def valid(cand: Set[str]) -> bool:
        rest = (held | cand) - {t}
        return (
            _separated(cut, m, y, held | cand)
            and _separated(no_tm, t, y, rest)
            and _separated(no_t, t, m, rest)
        )

    kept = set(extra)
    if not valid(kept):
        return kept
    for x in sorted(extra, key=lambda n: (n in toward_y, n)):
        if valid(kept - {x}):
            kept.discard(x)
    return kept


def _separated(graph: Any, m: str, y: str, held: Set[str]) -> bool:
    """Whether ``m`` and ``y`` are d-separated given ``held`` in ``graph``."""
    import networkx as nx

    test = getattr(nx, "is_d_separator", None) or getattr(nx, "d_separated")
    return bool(test(graph, {m}, {y}, set(held)))


def _also_and_split(
    gml: str,
    t: str,
    m: str,
    y: str,
    columns: Set[str],
    hidden: Set[str],
    backdoor: Iterable[str] = (),
) -> Tuple[List[str], Optional[str]]:
    """What else the direct effect holds equal, or why it cannot be told from the indirect one.

    The natural direct effect is the change in the outcome with the mediator at
    the value it takes anyway. Holding the attribute's backdoor set equal is not
    enough for that. A cause of the mediator and of the outcome that the
    attribute does not cause confounds the mediator's own effect, and left out
    it biases the direct effect: by +0.44 in simulation, for an attribute stored
    as numbers as much as for one stored as text. So every measured parent of
    the mediator or of the outcome that the attribute does not cause is held
    equal too (the first element).

    No adjustment helps when a cause of both is one the attribute causes itself
    (holding it equal removes part of the indirect effect, leaving it free
    confounds the mediator), or when it is hidden (a node the caller marks as
    not measured, or one with no column in the data). The direct and the
    indirect effect are then not identified apart, and the second element is the
    sentence that says why; only the total effect is reported. A node the
    attribute causes need not act on the mediator directly to do this: one that
    reaches the mediator through other nodes and reaches the outcome other than
    through the mediator does the same (measured with race causing L, L causing
    W, W causing M and L causing Y: a direct effect 0.043 too high, reported
    with no note before this check).

    The condition itself is tested: the mediator and the outcome must be
    d-separated by the attribute, the backdoor set and the other causes held
    equal, in the graph without the arrows out of the mediator, a hidden node
    never held. Only hidden parents of both were refused before: a hidden U
    causing M and, through K (which the attribute causes), Y gave a direct
    effect 0.347 too high, and U causing M and, through a hidden U2, Y 0.390 too
    high, reported with no note. When those variables do not separate them, the
    measured causes of the mediator or the outcome that the attribute does not
    cause are searched for a set that does, and the direct effect holds it too:
    with N causing a hidden A that causes M and a hidden B that causes Y, holding
    N measures the direct effect (bias +0.0010 over 100 seeds), where only the
    parents and the backdoor set were held and the split was refused. The set found
    is then reduced to a minimal one (see :func:`_fewest_extra`), so an instrument of
    the attribute is not held for nothing.
    """
    import networkx as nx

    graph = nx.parse_gml(gml)

    def parents(node: str) -> Set[str]:
        return {str(p) for p in graph.predecessors(node)} if node in graph else set()

    def measured(node: str) -> bool:
        return node in columns and node not in hidden

    caused = {str(n) for n in nx.descendants(graph, t)} if t in graph else set()
    route = {t, m, y}
    both = sorted((parents(m) & parents(y)) - route)
    for c in both:
        if c in caused and measured(c):
            return [], _caused_sentence(c, t, m, y)
    if m in graph and y in graph:
        ahead = {str(n) for n in nx.ancestors(graph, m)}
        without = graph.copy()
        without.remove_node(m)
        for c in sorted((caused & ahead) - route):
            if nx.has_path(without, c, y):
                return [], _caused_sentence(c, t, m, y)
    also = sorted(c for c in (parents(m) | parents(y)) - route if c not in caused and measured(c))
    if t in graph and m in graph and y in graph:
        cut = graph.copy()
        cut.remove_edges_from(list(graph.out_edges(m)))
        nodes = {str(n) for n in graph.nodes}
        held = ({t} | set(also) | {str(b) for b in backdoor if measured(str(b))}) & nodes
        if not _separated(cut, m, y, held):
            # Measured causes of M or Y that the attribute does not cause may hold them
            # apart: if any set of them does (with what is held already), the measured
            # ancestors of M, Y and the held set among them do (van der Zander, Liskiewicz
            # and Textor 2014), so that set is held too, whatever the names.
            ahead = {str(n) for n in nx.ancestors(graph, m) | nx.ancestors(graph, y)}
            allowed = {n for n in ahead - route - caused if measured(n)}
            reach = {str(a) for x in {m, y} | held for a in nx.ancestors(cut, x)}
            wider = held | (reach & allowed)
            if _separated(cut, m, y, wider):
                kept = _fewest_extra(graph, cut, t, m, y, held, wider - held)
                return sorted(set(also) | kept), None
            unseen = nodes - route - {n for n in nodes if measured(n)}
            # A hidden common cause only where a hidden node reaches both by paths that
            # pass no variable held equal (the outcome other than through the mediator)
            # and the hidden nodes, held, would close every path: a held collider
            # between a hidden cause of M and one of Y is an open path, not a common
            # cause (the review's G8, a backdoor S that hidden A and B cause).
            free = cut.copy()
            free.remove_nodes_from(list(wider))
            common = unseen & {str(a) for a in nx.ancestors(free, m)}
            common &= {str(a) for a in nx.ancestors(free, y)}
            if common and _separated(cut, m, y, wider | unseen):
                return [], (
                    f"The direct and indirect split is not identified: a hidden common cause "
                    f"of '{m}' and '{y}' is drawn in the graph, so no adjustment separates the "
                    f"direct effect from the indirect one. Only the total effect is reported."
                )
            return [], _open_path_sentence(m, y)
    return also, None


@dataclass
class _AnalysedRows:
    """The rows one route is estimated on, and each column as it enters the fits."""

    index: pd.Index
    #: The outcome as a number and every other column used, over ALL rows: a
    #: quantity as a float, a text column as text (missing cells as NaN). An
    #: attribute that holds numbers is here too; a text attribute is not.
    columns: Dict[str, pd.Series]
    is_text: Dict[str, bool]
    #: Column to the cells that cannot be used in it, counted over all rows.
    unreadable: Dict[str, int]
    n_before: int

    @property
    def n_dropped(self) -> int:
        return self.n_before - len(self.index)

    def column(self, name: str) -> pd.Series:
        return self.columns[name].loc[self.index]

    def listing(self) -> str:
        """Each column with cells that cannot be used, and how many: "E (2 of 588)"."""
        return ", ".join(
            f"{col} ({n} of {self.n_before})" for col, n in sorted(self.unreadable.items())
        )

    def note(self) -> Optional[str]:
        """Which cells could not be used, in the sentence the numeric path always wrote."""
        if not self.unreadable:
            return None
        return (
            f"Unreadable values were DROPPED, not imputed: {self.listing()}. "
            f"{self.n_dropped} of {self.n_before} row(s) left the NDE regression; "
            f"it rests on the {len(self.index)} row(s) that carry a value for "
            f"every variable."
        )


def _finite(values: pd.Series) -> pd.Series:
    """A column read as numbers, an infinite value as an empty cell.

    G2 audit (2026-12-01): one infinite outcome cell in 400 rows refused the whole
    decomposition ("Mediation raised: endog contains inf or nans"), while the same
    cell empty was left out, counted and the rest measured. An infinite value
    carries no measurement either, so it is counted and left out the same way.
    """
    number = values.astype(float)
    return number.where(np.isfinite(number.to_numpy()))


def _analysed_rows(
    data: pd.DataFrame, t: str, y: str, others: Sequence[str], *, text_attribute: bool
) -> _AnalysedRows:
    """One row set for the total and the direct effect of one route.

    A row leaves when its attribute cell cannot be used (a missing cell of a
    text attribute belongs to no group; a cell of a numeric one that does not
    read as a number is unreadable), when the outcome does not read as a
    number, or when any other column used is unusable. An infinite value is
    unreadable as an empty cell is (see :func:`_finite`). Every such cell is
    counted, the share that left is checked against MAX_UNREADABLE_SHARE, and no
    value is ever filled in. The stress tests take their rows from here too.

    BGL-S2 (2026-09-16): a cell that did not read as a number used to be filled
    with the column mean. With half the mediator recorded as 'unknown' that
    turned a true split of NDE 1.0, NIE 6.0 into nde=5.4055, nie=1.3583, with no
    note: the conclusion inverted.

    A column of which no cell reads as a number is text, and only a missing cell
    is unusable in it. A column holding any number is a quantity, and every cell
    that does not read as a number is unusable, whichever side of half way the
    readable ones fall (BGL-S2b, 2026-09-17): with 201 of 400 mediator cells
    recorded as 'unknown' the column is not a set of 200 labels but a quantity
    mostly not recorded, and the ceiling refuses it.
    """
    unreadable: Dict[str, int] = {}
    columns: Dict[str, pd.Series] = {}
    is_text: Dict[str, bool] = {}
    if text_attribute:
        drop = data[t].isna()
    else:
        t_num = _finite(pd.to_numeric(data[t], errors="coerce"))
        columns[t] = t_num
        is_text[t] = False
        drop = t_num.isna()
    if drop.any():
        unreadable[t] = int(drop.sum())
    y_num = _finite(pd.to_numeric(data[y], errors="coerce"))
    columns[y] = y_num
    is_text[y] = False
    if y_num.isna().any():
        unreadable[y] = int(y_num.isna().sum())
        drop = drop | y_num.isna()
    for c in others:
        if c in columns or c == t or c not in data.columns:
            continue
        s = data[c]
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().any():
            num = _finite(num)
            mask = num.isna()
            columns[c] = num
            is_text[c] = False
        else:
            mask = s.isna()
            columns[c] = s.astype(object).where(~mask)
            is_text[c] = True
        if mask.any():
            unreadable[c] = int(mask.sum())
            drop = drop | mask
    return _AnalysedRows(
        index=data.index[~drop.to_numpy()],
        columns=columns,
        is_text=is_text,
        unreadable=unreadable,
        n_before=len(data),
    )


#: A column a fit holds equal: its name, its values over the rows of the fit (a
#: float, or text, where an empty cell is one more value), and whether it is text.
_Held = Tuple[str, np.ndarray, bool]


def _coded(values: np.ndarray, is_text: bool) -> np.ndarray:
    """A column as the identification checks take it.

    A quantity as itself. Text as one 0/1 column per value but one, an empty cell
    being one more value; which value is left out changes no answer, since the
    intercept stands for it.
    """
    if not is_text:
        return np.asarray(values, dtype=float).reshape(-1, 1)
    codes, _ = pd.factorize(pd.Series(values, dtype=object), use_na_sentinel=False)
    width = int(codes.max()) + 1 if len(codes) else 0
    if width < 2:
        return np.empty((len(codes), 0))
    return np.column_stack([(codes == k).astype(float) for k in range(1, width)])


class _RowSpace:
    """Which effects a least-squares fit on the design ``X`` determines.

    An effect is a weighted sum of the fit's coefficients, ``c @ beta``. The fit
    determines it when ``c`` is a combination of the design's rows: every
    solution of the fit then gives it the same value. Otherwise a solver answers
    with the minimum-norm solution, and the number moves with any recoding that
    leaves the data as they are (a column shifted by a constant, a value
    renamed): no measurement, the defect BGL-S2 refuses for a constant
    treatment. Columns are scaled to a largest size of 1 first, so that a column
    in large units (an income) and a 0/1 column are judged on one footing;
    scaling changes no answer. Ranks use numpy's default tolerance.
    """

    def __init__(self, X: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        #: False when a cell is not a finite number. The fit itself then fails and
        #: says why ("exog contains inf or nans"), so nothing is judged here and
        #: every effect counts as determined.
        self.judged = bool(np.isfinite(X).all())
        self.rank = 0
        self.tol = 0.0
        self.top = np.ones(X.shape[1])
        self.basis = np.empty((0, X.shape[1]))
        if not self.judged:
            return
        top = np.abs(X).max(axis=0)
        top[top == 0] = 1.0
        self.top = top
        try:
            _, s, vt = np.linalg.svd(X / top, full_matrices=False)
        except np.linalg.LinAlgError:
            # Left to the fit, as a cell that is not finite is.
            self.judged = False
            return
        self.tol = float(s.max()) * max(X.shape) * float(np.finfo(float).eps)
        self.rank = int((s > self.tol).sum())
        # Rows with the design's row space and its singular values: appending c to
        # them adds to the rank exactly when appending c to the scaled design does.
        self.basis = s[: self.rank, None] * vt[: self.rank]

    def determines(self, c: np.ndarray) -> bool:
        if not self.judged:
            return True
        scaled = np.asarray(c, dtype=float) / self.top
        stacked = np.vstack([self.basis, scaled[None, :]])
        return int(np.linalg.matrix_rank(stacked, tol=self.tol)) == self.rank


def _design(D: np.ndarray, mains: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """The intercept, the attribute's columns ``D`` and the columns held equal, and the
    effect of each column of ``D`` (its own coefficient, row j of the second array).

    This is the fit with one slope per column held equal for every group. The
    fits that give the numbers let each group have its own slopes, taking from
    this one every slope a group's rows cannot give (see ``_contrasts``), so an
    effect this fit determines they determine as well, and one it does not
    determine no fit of these rows does.
    """
    n, k = D.shape
    X = np.column_stack([np.ones((n, 1)), D] + [np.asarray(b, dtype=float) for b in mains])
    effects = np.zeros((k, X.shape[1]))
    for j in range(k):
        effects[j, 1 + j] = 1.0
    return X, effects


def _fewest(fails: Callable[[List[int]], bool], n: int) -> List[int]:
    """One index for which ``fails`` holds alone, else a set of indices for which it
    holds together and holds for no smaller set left by dropping one of them."""
    for i in range(n):
        if fails([i]):
            return [i]
    keep = list(range(n))
    for i in range(n):
        rest = [k for k in keep if k != i]
        if rest and fails(rest):
            keep = rest
    return keep


class _Effects:
    """The effect of each column of ``D`` in one fit: determined by the fit, or what stops it.

    ``mains`` are the columns the fit holds equal.
    """

    def __init__(self, D: np.ndarray, mains: Sequence[_Held]) -> None:
        self.D = np.asarray(D, dtype=float).reshape(len(D), -1)
        self.mains = list(mains)
        self._blocks = [_coded(v, is_text) for _, v, is_text in self.mains]
        X, self._effects = _design(self.D, self._blocks)
        self._space = _RowSpace(X)

    def determined(self, j: int) -> bool:
        return self._space.determines(self._effects[j])

    def _fails(self, j: int, idx: Sequence[int]) -> bool:
        X, effects = _design(self.D, [self._blocks[i] for i in idx])
        return not _RowSpace(X).determines(effects[j])

    def culprits(self, j: int) -> List[_Held]:
        """The columns held equal that column j's rows coincide with: one alone if one
        does it, else the fewest that do it together. Adding a column to a fit never
        makes an undetermined effect determined, so the search starts from them all."""
        keep = _fewest(lambda idx: self._fails(j, idx), len(self.mains))
        return [self.mains[i] for i in keep]


def _number_text(value: float) -> str:
    """A number as a sentence prints it: 1 for a whole number, else its repr."""
    number = float(value)
    return str(int(number)) if math.isfinite(number) and number.is_integer() else repr(number)


def _shown(values: np.ndarray, is_text: bool) -> List[str]:
    """The distinct values in order, as a sentence names them; an empty cell last."""
    if not is_text:
        return [_number_text(v) for v in sorted({float(v) for v in values})]
    cells = pd.Series(values, dtype=object)
    shown = [repr(v) for v in sorted({str(v) for v in cells[cells.notna()]})]
    return shown + (["an empty cell"] if cells.isna().any() else [])


def _listed(shown: Sequence[str]) -> str:
    """Values as a sentence lists them: 'a' or 'b', the ninth on as 'or k more'."""
    extra = len(shown) - _LISTED
    return " or ".join(shown[:_LISTED]) + (f" or {extra} more" if extra > 0 else "")


def _values_text(values: np.ndarray, is_text: bool) -> str:
    return _listed(_shown(values, is_text))


def _names_text(names: Sequence[str]) -> str:
    quoted = [f"'{n}'" for n in names]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


def _held_text(columns: Sequence[_Held], held_by: np.ndarray) -> Tuple[str, str]:
    """What the rows ``held_by`` hold in ``columns``, and the columns, as a sentence says them."""
    names = _names_text([c[0] for c in columns])
    if len(columns) == 1:
        _, values, is_text = columns[0]
        return f"{_values_text(values[held_by], is_text)} for {names}", names
    return f"values for {names}", names


def _unidentified(effects: _Effects, j: int, held_by: np.ndarray) -> Optional[Tuple[str, str]]:
    """None when the fit determines column j's effect; else what the rows ``held_by`` (the
    group's rows, or those of the attribute's largest value) hold in the columns that
    coincide with them, and those columns, as a sentence says them."""
    if effects.determined(j):
        return None
    columns = effects.culprits(j)
    if not columns:
        # Not reached: a group column with rows of its own and of the reference is
        # never a combination of the intercept and the other groups' columns, and a
        # constant attribute is refused before any fit.
        return None
    return _held_text(columns, held_by)


def _total_reason(
    effects: _Effects, t: str, j: int, held_by: np.ndarray, g: str, r: str
) -> Optional[str]:
    """Why the total effect of column j cannot be estimated from these rows, or None.

    Judged on the columns the total-effect fit holds equal (the backdoor set and
    every effect modifier, a parent of the outcome or of the mediator that the
    attribute does not cause), never on the direct-effect fit: the total effect
    holds no mediator equal. It fails when the rows of the group are rows those
    columns already tell apart (all 60 'Asian' rows were the only rows with C
    'island'; measured: an 'Asian' total effect of 2.04 and a direct effect of
    1.45 whose true value is 1.0, with no note, and a stress-tested base estimate
    of 2.04 with an E-value of 5.8; the same rows coded 0 and 1 gave 2.03 and
    1.51). A group whose rows merely lack some values of a column is measured:
    it takes that column's slope from every group together, and says so.
    """
    found = _unidentified(effects, j, held_by)
    if found is None:
        return None
    return _not_identified_sentence(t, g, r, *found)


@dataclass
class _Route:
    """What one route is estimated with, once identification and the rows are settled."""

    backdoor: List[str]
    #: Causes of the mediator or the outcome beyond the backdoor set, held equal too.
    also: List[str]
    #: Why the direct and indirect split is not identified; None when it is.
    split: Optional[str]
    rows: _AnalysedRows
    notes: List[str]
    #: DoWhy's effect modifiers among the data columns: the parents (and further
    #: causes) of the outcome that the attribute does not cause and that do not
    #: cause it. The total-effect fit holds them equal beside the backdoor set.
    modifiers: List[str] = field(default_factory=list)

    def _held(self, names: Iterable[str]) -> List[_Held]:
        return [(c, self.rows.column(c).to_numpy(), self.rows.is_text[c]) for c in names]

    @property
    def total_names(self) -> List[str]:
        """The columns the total-effect fit holds equal, in name order."""
        return sorted(set(self.backdoor) | set(self.modifiers))

    def total_effects(self, D: np.ndarray) -> _Effects:
        """Identification of the total effect for the attribute's columns ``D``."""
        return _Effects(D, self._held(self.total_names))

    def direct_effects(self, D: np.ndarray, m: str) -> _Effects:
        """Identification of the direct effect: the mediator, the backdoor set and the
        other causes held equal."""
        return _Effects(D, self._held([m] + sorted(self.backdoor) + sorted(self.also)))

    def mediator(self, m: str) -> _Held:
        return self._held([m])[0]

    def direct_covariates(self) -> List[_Held]:
        """The backdoor set and the other causes, as the direct-effect fits take them."""
        return self._held(sorted(set(self.backdoor) | set(self.also)))

    def adjusted_notes(self, t: str) -> List[str]:
        notes: List[str] = []
        if self.backdoor:
            notes.append("NDE adjusted for backdoor set: " + ", ".join(self.backdoor))
        if self.also:
            notes.append(
                f"NDE also adjusted for causes of the mediator or the outcome that '{t}' does "
                f"not cause: {', '.join(self.also)}"
            )
        return notes


def _not_identified_by_graph(t: str, y: str) -> str:
    """The total effect has no backdoor adjustment in the graph (a hidden common cause
    of the attribute and the outcome, or of the attribute and the mediator): the
    sentence the identification op writes for it."""
    return (
        f"A directed path from '{t}' to '{y}' exists, and DoWhy found no identification "
        f"strategy for it with the variables available."
    )


def _no_path_sentence(t: str, y: str) -> str:
    """The stated graph draws no directed path from the attribute to the outcome."""
    return (
        f"The graph holds no directed path from '{t}' to '{y}', so it asserts there is "
        f"no effect to decompose. Nothing was estimated: no total, direct or indirect "
        f"effect is reported, because a zero here would be the graph's, not the data's."
    )


def _no_route_through(gml: str, t: str, m: str, y: str) -> Optional[str]:
    """The sentence refusing the split when the graph draws no directed path from ``t``
    through ``m`` to ``y``, else None.

    G2 audit (2026-12-01): on a graph without the arrow A -> M the decomposition still
    reported an indirect effect of 1.251 "through M" (proportion 0.364) with no note,
    the same numbers as on the graph that draws A -> M -> Y. The graph asserts that no
    part of the effect runs through M, so a difference read from the data there is
    not an indirect effect of the graph; the total effect does not depend on it.
    """
    import networkx as nx

    try:
        graph = nx.parse_gml(gml)
    except Exception:  # noqa: BLE001 - identification has already read this graph
        return None
    if t not in graph or y not in graph:
        return None
    if m in graph and nx.has_path(graph, t, m) and nx.has_path(graph, m, y):
        return None
    return (
        f"The direct and indirect split is not identified: the graph draws no directed "
        f"path from '{t}' through '{m}' to '{y}', so it asserts that no part of the effect "
        f"runs through '{m}', and an indirect effect read from the data would be the data "
        f"disagreeing with the graph, not a measurement. Only the total effect is reported."
    )


def _total_names(
    CausalModel: Any, gml: str, data: pd.DataFrame, t: str, y: str
) -> Tuple[List[str], List[str], bool, bool]:
    """The backdoor set and DoWhy's effect modifiers of ``t`` on ``y`` among the data
    columns, whether the graph draws no directed path from ``t`` to ``y``, and whether
    the total effect is identified by adjustment."""
    model = CausalModel(data=data, treatment=t, outcome=y, graph=gml)
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    _settle_backdoor(model, estimand)
    no_path = bool(getattr(estimand, "no_directed_path", False))
    estimands = getattr(estimand, "estimands", None) or {}
    identified = no_path or estimands.get("backdoor") is not None
    backdoor = [
        c
        for c in (estimand.get_backdoor_variables() or [])
        if c in data.columns and c not in (t, y)
    ]
    modifiers = sorted(
        {c for c in (model.get_effect_modifiers() or []) if c in data.columns and c not in (t, y)}
    )
    return backdoor, modifiers, no_path, identified


def _settle_backdoor(model: Any, estimand: Any) -> None:
    """Make DoWhy's default backdoor set the same in every process.

    DoWhy keeps the valid sets of the smallest size (and of the largest) it finds and
    takes, among those with the fewest instruments, the smallest; a tie goes to the
    first key of a Python set, so it follows PYTHONHASHSEED (race <- X3 -> X1 -> Y:
    X1 under hash seed 1, X3 under 2 to 6, and a total effect of -1.3195 against
    -1.3551 on the same data). The same order with the tie broken by the sorted
    names, and the set sorted: where one set is best, it is DoWhy's own."""
    sets = getattr(estimand, "backdoor_variables", None)
    if not isinstance(sets, dict):
        return
    keys = [k for k, v in sets.items() if k != "backdoor" and v is not None]
    if not keys or sets.get("backdoor") is None:
        return
    try:
        from dowhy.graph import get_instruments

        instruments = {
            str(v)
            for v in get_instruments(
                model._graph._graph, estimand.treatment_variable, estimand.outcome_variable
            )
        }
    except Exception:  # pragma: no cover - a DoWhy without these names keeps its own pick
        return

    def order(k: str) -> Tuple[int, int, Tuple[str, ...]]:
        names = tuple(sorted(str(v) for v in sets[k]))
        return (len(set(names) & instruments), len(names), names)

    best = min(keys, key=order)
    sets[best] = sorted(sets[best], key=str)
    sets["backdoor"] = sets[best]
    # get_backdoor_variables() reads this key until an estimator sets its own method.
    estimand.default_backdoor_id = best
    estimands = getattr(estimand, "estimands", None)
    if isinstance(estimands, dict) and best in estimands:
        estimands["backdoor"] = estimands[best]


def _prepare_route(
    CausalModel: Any,
    gml: str,
    data: pd.DataFrame,
    t: str,
    y: str,
    m: str,
    hidden: Set[str],
    result: MediationResult,
    *,
    text_attribute: bool,
) -> Tuple[Optional[_Route], List[str]]:
    """Identification, the analysed rows and the refusals every route shares.

    Returns the route, or None with the notes of a refusal (a refusal that is
    also a warning is added to ``result.warnings`` here).
    """
    backdoor, modifiers, no_path, identified = _total_names(CausalModel, gml, data, t, y)
    if not identified:
        # DoWhy's estimate is then None and float(None) raised "float() argument must be
        # a string or a real number, not 'NoneType'" into the note.
        return None, [_not_identified_by_graph(t, y)]
    if no_path:
        # R-06 audit (2026-11-30): the total effect was set to 0.0 here, the
        # value the graph asserts, while the direct effect was fitted on the data,
        # so a raw gap of 2.53 read total 0, direct 1.786 and indirect -1.786:
        # an indirect effect minted from the graph's zero. A graph without the
        # path is answered as such, never as a measured zero (as
        # scm_counterfactual_fairness does).
        note = _no_path_sentence(t, y)
        result.warnings.append(f"{t} -> {m} -> {y}: {note}")
        return None, [note]
    backdoor = [c for c in backdoor if c != m]
    modifiers = [c for c in modifiers if c != m]
    also, split = _also_and_split(
        gml, t, m, y, {str(c) for c in data.columns}, hidden, backdoor=backdoor
    )
    also = [c for c in also if c not in backdoor]
    if split is None:
        split = _no_route_through(gml, t, m, y)
    rows = _analysed_rows(
        data, t, y, [m] + backdoor + modifiers + also, text_attribute=text_attribute
    )
    notes: List[str] = []
    unreadable = rows.note()
    if unreadable is not None:
        notes.append(unreadable)
    share = (rows.n_dropped / rows.n_before) if rows.n_before else 1.0
    if share > MAX_UNREADABLE_SHARE:
        refusal = (
            f"Refused: {rows.n_dropped} of {rows.n_before} row(s) "
            f"({share:.1%}) have a value that cannot be read in "
            f"{', '.join(sorted(rows.unreadable))}, above the "
            f"{MAX_UNREADABLE_SHARE:.0%} ceiling. The decomposition "
            f"is NOT reported on the remainder: whether the "
            f"unreadable rows differ from the readable ones cannot "
            f"be established from the readable ones. Nothing was "
            f"measured for the direct and indirect split."
        )
        result.warnings.append(f"{t} -> {m} -> {y}: {refusal}")
        return None, notes + [refusal]
    if len(rows.index) < 5:
        return None, notes + [
            f"Not enough rows for mediation after dropping unreadable "
            f"values: {len(rows.index)} left of {rows.n_before}."
        ]
    return (
        _Route(
            backdoor=backdoor,
            also=also,
            split=split,
            rows=rows,
            notes=notes,
            modifiers=modifiers,
        ),
        [],
    )


def _total_effect_data(data: pd.DataFrame, rows: _AnalysedRows) -> pd.DataFrame:
    """The analysed rows for the fits: every data column kept, so identification is
    the same as on the full data; the outcome and every quantity used as floats."""
    kdata = data.loc[rows.index].copy()
    for c in rows.columns:
        kdata[c] = rows.column(c)
    return kdata


def _set_share(dec: MediationDecomposition, y_spread: float, t_spread: float) -> None:
    """The indirect effect and the share mediated, from the total and the direct effect."""
    if (
        dec.total_effect is None
        or not math.isfinite(dec.total_effect)
        or dec.natural_direct_effect is None
    ):
        dec.notes.append(
            "The total effect estimator returned no finite value, so "
            "the indirect effect and proportion mediated could not be "
            "derived from it. The direct effect above is measured."
        )
        return
    dec.natural_indirect_effect = dec.total_effect - dec.natural_direct_effect
    # BGL-S2b (2026-09-17): the floor was the ABSOLUTE 1e-9, which a fitted OLS
    # coefficient practically never lands under, so the "undefined" branch was
    # unreachable and a total effect that is numerical noise still produced a
    # printed proportion. The floor is relative to the spread the total effect
    # explains in the outcome: a total effect that moves Y across the observed
    # range of the attribute by less than a millionth of Y's own spread is
    # noise, at any scale. For a contrast of two groups the attribute's spread is
    # that of its 0/1 column over the two groups' rows.
    explains = abs(dec.total_effect) * t_spread
    floor = 1e-6 * y_spread if y_spread > 0 else 1e-9
    if explains > floor:
        dec.proportion_mediated = dec.natural_indirect_effect / dec.total_effect
        # A ratio outside [0, 1] is not a SHARE, and it was printed as one with
        # notes=[]. Measured on a DGP whose direct and indirect effects nearly
        # cancel (total -0.1736): proportion_mediated came back -33.06. The
        # number is arithmetically right and reads as nonsense, so it is
        # labelled rather than deleted: the effects themselves are still the
        # measurement.
        prop = dec.proportion_mediated
        if not 0.0 <= prop <= 1.0:
            dec.notes.append(
                f"proportion_mediated is {prop:.4g}, OUTSIDE "
                f"[0, 1], so it is not a share of the "
                f"disparity: the direct and indirect effects "
                f"have opposite signs (inconsistent "
                f"mediation), or the total effect "
                f"({dec.total_effect:.4g}) sits near the point "
                f"where they cancel. Read the two effects, "
                f"not the ratio."
            )
    else:
        dec.notes.append(
            f"proportion_mediated is undefined: the total "
            f"effect ({dec.total_effect:.4g}) is "
            f"indistinguishable from zero at the scale of "
            f"this data, so there is no disparity for a "
            f"share of it to be mediated."
        )


def _assumed_notes(
    t: str, shown: Mapping[str, str], about: Sequence[Tuple[str, str, Iterable[str]]]
) -> List[str]:
    """One sentence per group and variable for the slopes a group takes from every group.

    ``about`` holds (group, variable, columns); ``shown`` prints a group as the
    sentence names it. A group and variable named twice are merged, in order.
    """
    merged: Dict[Tuple[str, str], Set[str]] = {}
    for g, v, names in about:
        merged.setdefault((g, v), set()).update(n for n in names if n != v)
    return [
        _shared_slope_sentence(t, shown[g], _names_text(sorted(names)), v)
        for (g, v), names in merged.items()
        if names
    ]


def _total_failure(
    t: str,
    y: str,
    g: str,
    r: str,
    held: Optional[Tuple[str, str]],
    thin: Sequence[Tuple[str, List[str], float]],
    shown: Mapping[str, str],
) -> Optional[Callable[[bool], str]]:
    """None when the total effect of a contrast is measured; else the sentence that says
    why, given whether the direct effect is still reported."""
    if held is not None:
        found = held
        return lambda kept: (_total_not_identified_sentence if kept else _not_identified_sentence)(
            t, g, r, *found
        )
    if thin:
        who, names, k = thin[0]
        return lambda kept: _thin_support_sentence(
            t, shown[who], _names_text(names), y, k, _ONLY_DIRECT if kept else _NOTHING
        )
    return None


def _direct_failure(
    t: str,
    y: str,
    m: str,
    g: str,
    r: str,
    split: Optional[str],
    split_held: Optional[Tuple[str, str]],
    unknown: Sequence[str],
    thin: Sequence[Tuple[str, str, List[str], float]],
    shown: Mapping[str, str],
) -> Optional[str]:
    """None when the direct effect of a contrast is measured; else the sentence that says
    why (the total effect is reported beside it)."""
    if split is not None:
        return split
    if split_held is not None:
        return _split_not_identified_sentence(t, g, r, *split_held)
    if unknown:
        return _mediator_unknown_sentence(t, r, m, _names_text(unknown))
    if thin:
        who, var, names, k = thin[0]
        v = y if var == "y" else m
        return _thin_support_sentence(t, shown[who], _names_text(names), v, k, _ONLY_TOTAL)
    return None


def _little_information(
    t: str,
    y: str,
    m: str,
    total: Sequence[Tuple[str, List[str], float]],
    total_shown: Mapping[str, str],
    direct: Sequence[Tuple[str, str, List[str], float]],
    direct_shown: Mapping[str, str],
) -> Optional[str]:
    """The note for a measured contrast whose slopes taken from every group give it the
    information of at least 5 rows but fewer than 30 (the entries of the thin checks read
    at 30, for the effects reported), naming the least informed of them; None if none.
    Each ``*_shown`` prints the groups of its entries."""
    found = [(k, total_shown[who], y, names) for who, names, k in total if k >= _MIN_GROUP_ROWS]
    found += [
        (k, direct_shown[who], y if var == "y" else m, names)
        for who, var, names, k in direct
        if k >= _MIN_GROUP_ROWS
    ]
    if not found:
        return None
    k, group, v, names = min(found, key=lambda e: e[0])
    return _little_information_sentence(t, group, _names_text(names), v, k)


def _reference_island(held: Sequence["_Held"], t: str, r: str, labels: np.ndarray) -> Optional[str]:
    """The note for a reference group whose rows are the only rows that hold some values of
    a text column held equal (``held``: every contrast with it is then refused), or None."""
    reference = np.asarray(labels).astype(str) == r
    for name, values, is_text in held:
        if not is_text or not reference.any() or reference.all():
            continue
        cells = pd.Series(values, dtype=object).astype(str)
        own, rest = set(cells[reference]), set(cells[~reference])
        if own and not own & rest:
            listed = _values_text(np.asarray(values)[reference], True)
            return _reference_island_sentence(t, repr(r), listed, name)
    return None


def _decompose_quantity(
    CausalModel: Any,
    gml: str,
    data: pd.DataFrame,
    t: str,
    y: str,
    m: str,
    result: MediationResult,
    hidden: Set[str],
) -> MediationDecomposition:
    """The decomposition of one route for an attribute that holds numbers.

    Every effect is for one step up in the attribute, averaged over the rows. An
    attribute that holds two numbers is two groups, fitted as two groups of a text
    attribute are, so a 0/1 attribute gives exactly what the same rows as two text
    groups give; one that holds three numbers or more is fitted with the attribute
    times each covariate (and, for the direct effect, times the mediator), so the
    effect of a step may vary with them, and its direct effect holds the mediator at
    the value each row holds, the same average step as the total effect. Both
    effects rest on the same rows.
    """
    route = f"{t} -> {m} -> {y}"
    # Positions, not labels: a frame with repeated index labels would otherwise
    # multiply rows wherever a subset is taken by label below.
    data = data.reset_index(drop=True)
    dec = MediationDecomposition(treatment=t, outcome=y, mediator=m)
    # Guarded ABOVE the estimator, not inside the regression branch: the total
    # effect is fitted on the same constant treatment and is no more identified
    # than the NDE is, so refusing only the NDE would leave the same fabrication
    # standing one field over. Both the treatment and the MEDIATOR have to vary:
    # the decomposition is a contrast in one held at the other, and either one
    # constant makes the design rank deficient (see _constant_treatment_reason).
    reason = _constant_treatment_reason(data, t, "treatment") or (
        _constant_treatment_reason(data, m, "mediator")
    )
    if reason is not None:
        dec.notes.append(reason)
        result.warnings.append(f"{route}: {reason}")
        return dec
    try:
        prepared, refusal = _prepare_route(
            CausalModel, gml, data, t, y, m, hidden, result, text_attribute=False
        )
        if prepared is None:
            dec.notes.extend(refusal)
            return dec
        dec.notes.extend(prepared.notes)
        frame = pd.DataFrame({t: prepared.rows.column(t), m: prepared.rows.column(m)})
        post = _constant_treatment_reason(
            frame, t, "treatment (after dropping unreadable rows),"
        ) or _constant_treatment_reason(frame, m, "mediator (after dropping unreadable rows),")
        if post is not None:
            dec.notes.append(post)
            result.warnings.append(f"{route}: {post}")
            return dec
        for col, lbl in ((t, "treatment"), (m, "mediator")):
            thin = _thin_contrast_note(frame, col, lbl)
            if thin is not None:
                dec.notes.append(thin)
        whole = _whole_numbers_note(prepared.rows.column(t), t)
        if whole is not None:
            dec.notes.append(whole)
        # Only where a fit cannot estimate the attribute's own effect: a fit whose
        # other columns are collinear among themselves still measures it.
        T = prepared.rows.column(t).to_numpy(dtype=float)
        top, bottom = float(T.max()), float(T.min())
        largest, smallest = _number_text(top), _number_text(bottom)
        two = len(np.unique(T)) == 2
        D = T[:, None]
        no_total = _unidentified(prepared.total_effects(D), 0, T == top)
        no_split = None
        if prepared.split is None:
            no_split = _unidentified(prepared.direct_effects(D, m), 0, T == top)
        if no_total is not None and (prepared.split is not None or no_split is not None):
            unmeasured = _not_identified_sentence(t, largest, smallest, *no_total)
            dec.notes.append(unmeasured)
            result.warnings.append(f"{route}: {unmeasured}")
            return dec

        kdata = _total_effect_data(data, prepared.rows)
        shown = {"lo": smallest, "hi": largest}
        total = _fit_total(kdata, t, y, prepared.total_names) if no_total is None else None
        tf = _total_failure(
            t, y, largest, smallest, no_total, _total_thin(total, 1.0, 0.0) if total else [], shown
        )
        if tf is None:
            # Set before the direct fit: an outcome that is not finite makes that fit
            # raise, and the total effect, not finite either, is then nulled and named.
            assert total is not None
            dec.total_effect = float(total.effect(1.0, 0.0))
        Y = prepared.rows.column(y).to_numpy(dtype=float)
        direct = None
        if prepared.split is None and no_split is None:
            direct = _fit_direct(kdata[t], prepared.mediator(m), prepared.direct_covariates(), Y)
            assert direct is not None  # the attribute varies on these rows (checked above)
        df_ = _direct_failure(
            t,
            y,
            m,
            largest,
            smallest,
            prepared.split,
            None if no_split is None else no_split,
            direct.unknown(1.0, 0.0) if direct else [],
            direct.thin(1.0, 0.0) if direct else [],
            shown,
        )
        if no_split is not None:
            df_ = _split_not_identified_sentence(t, largest, smallest, *no_split)
        if tf is not None and df_ is not None:
            unmeasured = tf(False)
            dec.notes.append(unmeasured)
            result.warnings.append(f"{route}: {unmeasured}")
            return dec
        if not two:
            dec.notes.append(_step_sentence(t))
        if two:
            n_hi, n_lo = int((T == top).sum()), int((T == bottom).sum())
            if min(n_hi, n_lo) < _SMALL_GROUP_ROWS:
                dec.notes.append(_small_group_sentence(t, largest, smallest, n_hi, n_lo))
        little = _little_information(
            t,
            y,
            m,
            _total_thin(total, 1.0, 0.0, _SMALL_GROUP_ROWS) if tf is None and total else [],
            shown,
            direct.thin(1.0, 0.0, _SMALL_GROUP_ROWS) if df_ is None and direct else [],
            shown,
        )
        if little is not None:
            dec.notes.append(little)
        about: List[Tuple[str, str, Iterable[str]]] = []
        if tf is None:
            assert total is not None
            about += [(g, y, names) for g, names in total.shared(1.0, 0.0).items()]
        else:
            dec.notes.append(tf(True))
        if df_ is not None:
            dec.notes.extend(_assumed_notes(t, shown, about))
            dec.notes.append(_straight_line_sentence(f"'{y}'"))
            dec.notes.append(df_)
            return dec
        assert direct is not None
        dec.natural_direct_effect = float(direct.effect(1.0, 0.0))
        about += direct.shared(1.0, 0.0, y, m)
        dec.notes.extend(_assumed_notes(t, shown, about))
        dec.notes.append(_straight_line_sentence(f"'{y}' and '{m}'"))
        dec.notes.append(
            _reference_direct_sentence(t, m, smallest) if two else _each_row_direct_sentence(m)
        )
        dec.notes.extend(prepared.adjusted_notes(t))
        if tf is None:
            _set_share(dec, float(np.std(Y)), float(np.std(T)))
    except Exception as exc:
        dec.notes.append(f"Mediation raised: {exc}")
    return dec


def _decompose_groups(
    CausalModel: Any,
    gml: str,
    data: pd.DataFrame,
    t: str,
    y: str,
    m: str,
    groups: _Groups,
    result: MediationResult,
    hidden: Set[str],
) -> List[MediationDecomposition]:
    """One decomposition per group of ``t`` against the reference, for one route.

    The total effect of each group is the mean over the analysed rows of the
    outcome its own least-squares fit predicts minus the one the reference's
    fit predicts, each fit holding the backdoor set and the effect modifiers
    equal (see ``_contrasts``); the stress tests give the same number. The
    direct effect is the same comparison of fits of the outcome on the mediator
    and the other causes of the mediator and the outcome, with the mediator at
    its mean in the reference group, on the same rows, so the indirect effect
    (total minus direct) compares like with like.
    """
    route = f"{t} -> {m} -> {y}"
    # Positions, not labels, as in _decompose_quantity.
    data = data.reset_index(drop=True)

    def refused(notes: List[str]) -> List[MediationDecomposition]:
        return [MediationDecomposition(treatment=t, outcome=y, mediator=m, notes=notes)]

    reason = _constant_treatment_reason(data, m, "mediator")
    if reason is not None:
        result.warnings.append(f"{route}: {reason}")
        return refused([reason])
    try:
        prepared, refusal = _prepare_route(
            CausalModel, gml, data, t, y, m, hidden, result, text_attribute=True
        )
        if prepared is None:
            return refused(refusal)
        shared = list(prepared.notes)
        labels = data.loc[prepared.rows.index, t].astype(str)
        present = {str(k): int(v) for k, v in labels.value_counts().items()}
        r = groups.reference
        if r not in present:
            note = _no_reference_rows_reason(t, r)
            result.warnings.append(f"{route}: {note}")
            return refused(shared + [note])
        mediator = prepared.rows.column(m)
        post = _constant_treatment_reason(
            pd.DataFrame({m: mediator}), m, "mediator (after dropping unreadable rows),"
        )
        if post is not None:
            result.warnings.append(f"{route}: {post}")
            return refused(shared + [post])
        # The caution the numeric path writes for a mediator few rows move (BGL-S2b).
        thin = _thin_contrast_note(pd.DataFrame({m: mediator}), m, "mediator")
        if thin is not None:
            shared.append(thin)
        # What the direct-effect fit holds equal: written beside a direct effect that
        # is reported, never beside an entry without one.
        adjusted = prepared.adjusted_notes(t) if prepared.split is None else []

        compared = [g for g in groups.others if g in present]
        gone = [g for g in groups.others if g not in present]
        n_r = present[r]
        out: List[MediationDecomposition] = []
        if compared:
            kdata = _total_effect_data(data, prepared.rows)
            kdata[t] = labels
            kdata, keys = _keyed(kdata, t, groups, present)
            D = np.column_stack([(labels == g).to_numpy(dtype=float) for g in compared])
            Y = prepared.rows.column(y).to_numpy(dtype=float)
            # A contrast neither of whose fits can be estimated from these rows is not
            # measured; one whose total effect cannot be keeps its direct effect, and
            # one whose direct effect cannot be keeps its total effect.
            rows_of = {g: (labels == g).to_numpy() for g in compared}
            total_checks = prepared.total_effects(D)
            no_total = {
                j: _unidentified(total_checks, j, rows_of[g]) for j, g in enumerate(compared)
            }
            no_split: Dict[int, Optional[Tuple[str, str]]] = {}
            if prepared.split is None:
                direct_checks = prepared.direct_effects(D, m)
                no_split = {
                    j: _unidentified(direct_checks, j, rows_of[g]) for j, g in enumerate(compared)
                }
            total = _fit_total(kdata, t, y, prepared.total_names)
            direct = None
            if prepared.split is None:
                direct = _fit_direct(
                    labels.reset_index(drop=True),
                    prepared.mediator(m),
                    prepared.direct_covariates(),
                    Y,
                )
            y_spread = float(np.std(Y))
            shown = {g: repr(g) for g in present}

            island = _reference_island(
                prepared._held(prepared.total_names), t, r, labels.to_numpy()
            )
            by_key = {keys[x]: repr(x) for x in present}
            for j, g in enumerate(compared):
                n_g = present[g]
                dec = MediationDecomposition(
                    treatment=t,
                    outcome=y,
                    mediator=m,
                    treatment_value=g,
                    control_value=r,
                    n_treatment=n_g,
                    n_control=n_r,
                    reference_source=groups.source,
                )
                if min(n_g, n_r) < _MIN_GROUP_ROWS:
                    # As the stress tests: a contrast of fewer than 5 rows on a side is
                    # not measured (measured with 2 'Asian' rows: a total effect of
                    # -1.08 against a truth of 0.79, published with a caution only).
                    dec.notes = [_thin_not_measured_sentence(t, g, r, n_g, n_r)] + shared
                    out.append(dec)
                    continue
                held, split_held = no_total[j], no_split.get(j)
                tf = _total_failure(
                    t,
                    y,
                    repr(g),
                    repr(r),
                    held,
                    _total_thin(total, keys[g], keys[r]) if held is None else [],
                    by_key,
                )
                fine = direct is not None and split_held is None
                df_ = _direct_failure(
                    t,
                    y,
                    m,
                    repr(g),
                    repr(r),
                    prepared.split,
                    split_held,
                    direct.unknown(g, r) if fine and direct is not None else [],
                    direct.thin(g, r) if fine and direct is not None else [],
                    shown,
                )
                if tf is not None and df_ is not None:
                    dec.notes = [tf(False)] + shared
                    if held is not None and island is not None:
                        dec.notes.append(island)
                    out.append(dec)
                    continue
                dec.notes.append(_contrast_sentence(t, g, r, n_g, n_r))
                dec.notes.extend(shared)
                if min(n_g, n_r) < _SMALL_GROUP_ROWS:
                    dec.notes.append(_small_group_sentence(t, repr(g), repr(r), n_g, n_r))
                little = _little_information(
                    t,
                    y,
                    m,
                    _total_thin(total, keys[g], keys[r], _SMALL_GROUP_ROWS) if tf is None else [],
                    by_key,
                    direct.thin(g, r, _SMALL_GROUP_ROWS) if df_ is None and direct else [],
                    shown,
                )
                if little is not None:
                    dec.notes.append(little)
                about: List[Tuple[str, str, Iterable[str]]] = []
                if tf is None:
                    value = total.effect(keys[g], keys[r])
                    dec.total_effect = float(value)
                    shared_by_key = total.shared(keys[g], keys[r])
                    about += [(x, y, shared_by_key.get(keys[x], [])) for x in (g, r)]
                else:
                    dec.notes.append(tf(True))
                if df_ is not None:
                    dec.notes.extend(_assumed_notes(t, shown, about))
                    dec.notes.append(_straight_line_sentence(f"'{y}'"))
                    dec.notes.append(df_)
                    out.append(dec)
                    continue
                assert direct is not None
                dec.natural_direct_effect = float(direct.effect(g, r))
                about += direct.shared(g, r, y, m)
                dec.notes.extend(_assumed_notes(t, shown, about))
                dec.notes.append(_straight_line_sentence(f"'{y}' and '{m}'"))
                dec.notes.append(_reference_direct_sentence(t, m, repr(r)))
                dec.notes.extend(adjusted)
                if tf is None:
                    pair = labels.isin([g, r]).to_numpy()
                    _set_share(dec, y_spread, float(np.std(D[pair, j])))
                out.append(dec)
        for g in gone:
            out.append(
                MediationDecomposition(
                    treatment=t,
                    outcome=y,
                    mediator=m,
                    treatment_value=g,
                    control_value=r,
                    n_treatment=0,
                    n_control=n_r,
                    reference_source=groups.source,
                    notes=[_no_group_rows_sentence(t, g, r)] + shared,
                )
            )
        return out
    except Exception as exc:
        return refused([f"Mediation raised: {exc}"])
