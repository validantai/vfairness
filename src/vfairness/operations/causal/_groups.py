"""The groups of a protected attribute stored as text, shared by the causal ops.

A protected attribute written as words (race as "White", "Black", "Asian") is a
set of groups, not a quantity. Its effect is not one number per step up: each
group is compared with one reference group, and every effect of the attribute is
one such contrast. This module decides when a column is read that way, which
group is the reference, and the internal category keys DoWhy is given.

Every name here starts with an underscore: nothing in this module is a public
unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

#: More groups than this are refused rather than compared one by one. The same
#: limit ``attribute.MAX_DISCRETE_LEVELS`` applies to a column of labels.
_MAX_GROUPS = 20

#: Rows below which a group's contrast is not measured (mediation) or not
#: stress-tested (refutation): the 5 the sibling ops treat as a minimum
#: (``mediate.MIN_ROWS_OFF_MODE``, ``refute.MIN_ROWS_FOR_REFUTATION``).
_MIN_GROUP_ROWS = 5

#: Group labels a sentence lists before it says how many more there are.
_LISTED = 8


def _is_group_column(s: pd.Series) -> bool:
    """True when the column is read as groups rather than as a quantity.

    Fewer than half of the cells that hold a value read as numbers: the line the
    mediation op has drawn between a quantity and a set of categories since
    BGL-S2b, which it drew on the cells left once the empty ones were dropped.
    An empty cell counts on neither side. Counted over every cell instead, a 0/1
    attribute with more than half of its cells empty became the groups '0.0'
    and '1.0', and a continuous one a refusal of 135 "text values". Booleans and
    numbers written as text read as numbers, a 0/1 column with a few "unknown"
    markers stays a quantity, and so does a column with no value at all.
    """
    num = pd.to_numeric(s, errors="coerce")
    # Twice the numbers below the cells that hold a value, not the numbers below
    # half of them rounded down: with 3 words and 2 numbers in 5 cells, ``5 // 2``
    # is 2 and the column was read as a quantity of which 3 cells cannot be read.
    return 2 * int(num.notna().sum()) < int(s.notna().sum())


def _match_group(labels: Iterable[str], value: Any) -> Optional[str]:
    """The group a named value stands for, or None when there is none.

    The same text first; otherwise the one group whose text matches once the
    spaces around both are trimmed. Case is never folded, and two groups that
    match after trimming match neither.
    """
    if value is None:
        return None
    names = list(labels)
    text = str(value)
    if text in names:
        return text
    trimmed = [g for g in names if g.strip() == text.strip()]
    return trimmed[0] if len(trimmed) == 1 else None


def _listing(labels: Iterable[str]) -> str:
    """Up to eight group labels in text order, then how many more there are."""
    names = sorted(labels)
    shown = ", ".join(repr(n) for n in names[:_LISTED])
    extra = len(names) - _LISTED
    return shown + (f" and {extra} more" if extra > 0 else "")


def _named(value: Any) -> Optional[str]:
    """A named reference as text, or None when nothing (or only spaces) was named."""
    if value is None:
        return None
    text = str(value)
    return text if text.strip() else None


@dataclass
class _Groups:
    """The groups of one text attribute and the reference they are compared with."""

    column: str
    #: Group label to its rows, over the rows that carry a group.
    counts: Dict[str, int]
    reference: str
    #: "named" when the caller named the reference, "largest" otherwise.
    source: str
    #: The value the caller named, as text; None when nothing was named.
    requested: Optional[str]
    #: All rows, and the rows whose cell is missing and so belongs to no group.
    n_rows: int
    n_no_group: int

    @property
    def others(self) -> List[str]:
        """The groups compared with the reference: largest first, ties in text order."""
        return sorted(
            (g for g in self.counts if g != self.reference),
            key=lambda g: (-self.counts[g], g),
        )

    @property
    def keys(self) -> Dict[str, str]:
        """Internal category keys, the reference first in sorted order.

        DoWhy one-hot encodes a category treatment and drops the value that
        sorts first. With raw labels that is the alphabetically first group, not
        the reference, and the estimate moves with the spelling of the labels
        whenever the outcome has a parent the attribute does not cause. Keyed,
        the dropped value is always the reference.
        """
        out = {self.reference: "g000"}
        for i, g in enumerate(self.others, start=1):
            out[g] = f"g{i:03d}"
        return out

    def reference_sentence(self) -> Optional[str]:
        """Why the reference is the largest group; None when the named one was found."""
        if self.source == "named":
            return None
        if self.requested is not None:
            return (
                f"The reference group {self.requested!r} named for '{self.column}' is not one "
                f"of its groups ({_listing(self.counts)}), so its largest group "
                f"{self.reference!r} is the reference instead."
            )
        return (
            f"No reference group was named for '{self.column}', so its largest group "
            f"{self.reference!r} ({self.counts[self.reference]} of "
            f"{sum(self.counts.values())} rows) is the reference each other group is "
            f"compared with."
        )


def _groups_for(data: pd.DataFrame, column: str, requested: Any = None) -> Optional[_Groups]:
    """The groups of ``column``, or None when it is a quantity (or not a column).

    The groups are the distinct texts of the cells that hold a value, with no
    trimming and no case folding; a missing cell belongs to no group. The
    reference is the named value when it matches a group (see
    :func:`_match_group`), else the largest group, ties to the label that sorts
    first. A result with fewer than two groups is returned as such, and the
    callers run their single-value paths for it.
    """
    if column not in data.columns:
        return None
    s = data[column]
    if not _is_group_column(s):
        return None
    present = s[s.notna()]
    counts = {str(k): int(v) for k, v in present.astype(str).value_counts().items()}
    asked = _named(requested)
    groups = _Groups(
        column=column,
        counts=counts,
        reference="",
        source="largest",
        requested=asked,
        n_rows=int(len(s)),
        n_no_group=int(len(s) - len(present)),
    )
    if not counts:
        return groups
    largest = min(counts, key=lambda g: (-counts[g], g))
    match = _match_group(counts, asked) if asked is not None else None
    if match is not None:
        groups.reference, groups.source = match, "named"
    else:
        groups.reference = largest
    return groups


def _keyed(
    frame: pd.DataFrame, column: str, groups: _Groups, present: Iterable[str]
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """``frame`` with ``column`` replaced by category keys of the groups in ``present``.

    A category column, not text: DoWhy's placebo refuter raises
    UnboundLocalError on the text dtype pandas 3 gives a CSV column of words.
    The caller has removed the rows that belong to no group.
    """
    wanted = set(present)
    keys = {g: k for g, k in groups.keys.items() if g in wanted}
    out = frame.copy()
    out[column] = pd.Categorical(
        out[column].astype(str).map(keys), categories=sorted(keys.values())
    )
    return out, keys


# Sentences. Each one is read by people, on a page that matches it word for word
# and says it in its own words: change one only together with that page's rule.


def _contrast_sentence(t: str, g: str, r: str, n_g: int, n_r: int) -> str:
    return (
        f"Contrast: '{t}' {g!r} against the reference group {r!r}, on {n_g} and {n_r} "
        f"row(s). Each effect is the change in the outcome when '{t}' is {g!r} instead "
        f"of {r!r}."
    )


def _no_group_sentence(groups: _Groups) -> Optional[str]:
    if not groups.n_no_group:
        return None
    return (
        f"{groups.n_no_group} of {groups.n_rows} row(s) hold no value for "
        f"'{groups.column}', so they belong to no group and were left out."
    )


def _too_many_groups_reason(groups: _Groups) -> Optional[str]:
    if len(groups.counts) <= _MAX_GROUPS:
        return None
    t = groups.column
    return (
        f"Refused: '{t}' holds {len(groups.counts)} different text values, more than the "
        f"{_MAX_GROUPS} groups this module compares one by one, so nothing was measured "
        f"for it. Merge rare values into larger groups, or record '{t}' as a number if it "
        f"is a quantity."
    )


def _thin_not_measured_sentence(t: str, g: str, r: str, n_g: int, n_r: int) -> str:
    """A contrast of a group (or a reference) with fewer than 5 rows: not measured, as the
    stress tests do not stress-test it."""
    return (
        f"Not measured: {g!r} of '{t}' has {n_g} row(s) and the reference group {r!r} has "
        f"{n_r}, below the {_MIN_GROUP_ROWS} this module treats as a minimum, so nothing was "
        f"measured for this contrast."
    )


def _no_reference_rows_reason(t: str, r: str) -> str:
    return (
        f"Refused: no row of the reference group {r!r} of '{t}' is left once the rows "
        f"with an unreadable value are left out, so no group was compared with it and "
        f"nothing was measured."
    )


def _no_group_rows_sentence(t: str, g: str, r: str) -> str:
    return (
        f"No row of {g!r} of '{t}' is left once the rows with an unreadable value are "
        f"left out, so it is not compared with {r!r}."
    )


def _contrasts_wrapper_sentence(t: str, k: int, r: str) -> str:
    return (
        f"'{t}' holds {k} groups, so its effect is {k - 1} contrasts, each group against "
        f"the reference group {r!r}, and each contrast is stress-tested on its own (see "
        f"contrasts). No single effect of '{t}' is reported."
    )


def _thin_not_tested_sentence(t: str, g: str, r: str, n_g: int, n_r: int) -> str:
    return (
        f"Not stress-tested: {g!r} of '{t}' has {n_g} row(s) and the reference group "
        f"{r!r} has {n_r}, below the {_MIN_GROUP_ROWS} this module treats as a minimum, "
        f"so this contrast was not stress-tested."
    )


def _stress_unreadable_sentence(listing: str, n_dropped: int, n_before: int, n_kept: int) -> str:
    """Rows the stress tests of a text attribute leave out for an empty cell: ``listing``
    names each column and its count ("E (2 of 588)") over the ``n_before`` rows that hold
    a group, as the decomposition's note does."""
    return (
        f"Unreadable values were DROPPED, not imputed: {listing}. {n_dropped} of {n_before} "
        f"row(s) left the stress tests; {n_kept} row(s) carry a value for every variable "
        f"they use."
    )


def _stress_ceiling_reason(n_dropped: int, n_before: int, columns: str, ceiling: float) -> str:
    """The stress tests of a text attribute refused for too many rows left out."""
    return (
        f"Refused: {n_dropped} of {n_before} row(s) ({n_dropped / n_before:.1%}) have a value "
        f"that cannot be read in {columns}, above the {ceiling:.0%} ceiling. The stress tests "
        f"are NOT run on the remainder: whether the unreadable rows differ from the readable "
        f"ones cannot be established from the readable ones. No base estimate is reported, "
        f"and robustness_score is unavailable."
    )


def _hidden_columns_sentence(names: str) -> str:
    """Columns of ``data`` whose names ``latent`` lists: left out of every fit, so a
    refusal they cause (a confounder named hidden) says what was dropped."""
    return f"The column(s) {names} named hidden (latent) were left out of every fit."


def _hidden_route_sentence(x: str, role: str) -> str:
    """A route whose attribute, mediator or outcome (``role``) ``latent`` names: a node
    cannot be both measured and hidden, and its column was used before (latent=["M"]
    with M in the data gave a direct effect from M's column)."""
    return f"Refused: '{x}' is named hidden (latent) and is also the {role} here, so nothing was measured."


def _budget_not_tested_sentence(t: str, g: str, budget_s: float) -> str:
    """A contrast not started because the time left could not hold it: the budget was
    spent, or the longest contrast run so far would have taken the tests past it."""
    return (
        f"Not stress-tested in this run: testing {g!r} as well would have taken the stress "
        f"tests of '{t}' past this module's time budget of {budget_s:.0f} s."
    )


def _not_identified_sentence(t: str, g: str, r: str, held: str, names: str) -> str:
    """A contrast the data cannot estimate: ``g`` and ``r`` are two values of ``t``
    as the sentence prints them ('Asian', or 1 for an attribute that holds numbers),
    ``held`` what every row of ``g`` holds ("'island' for 'C'"), ``names`` the
    columns it is held in ("'C'")."""
    return (
        f"Not identified: every row where '{t}' is {g} holds {held}, and no row where "
        f"'{t}' is {r} holds the same, so in these rows the effect of '{t}' cannot be told "
        f"apart from the effect of {names}, and nothing was measured for this contrast."
    )


def _shared_slope_sentence(t: str, g: str, names: str, v: str) -> str:
    """A contrast for which group ``g`` takes a slope from every group together.

    ``g`` is a value of ``t`` as the sentence prints it ('Asian', or 1 for an
    attribute that holds numbers), ``names`` the columns ("'C'" or "'C' and 'E'")
    and ``v`` the variable they act on (the outcome, or the mediator). The
    fallback is biased when the slope differs in that group and its rows' values
    of the column differ from the average (by about the difference of the slopes
    times the difference of the means).
    """
    return (
        f"Assumed for this contrast: the rows where '{t}' is {g} are too few or too alike "
        f"to show the effect of {names} on '{v}' within that group, so the effect measured "
        f"across all groups is used for them; if it differs in that group, the contrast is "
        f"biased."
    )


#: What a contrast keeps when one of its effects rests on too few rows.
_NOTHING = "nothing was measured for this contrast."
_ONLY_DIRECT = "only the direct effect is reported."
_ONLY_TOTAL = "only the total effect is reported."


def _thin_support_sentence(t: str, g: str, names: str, v: str, k: float, keeps: str) -> str:
    """Slopes group ``g`` takes from every group that give the contrast the information of
    only ``k`` rows (a value 59 of 60 'Asian' rows hold and 1 'White' row: about 2).
    ``keeps`` is one of the three endings above."""
    return (
        f"Too little information: the rows where '{t}' is {g} do not show the effect of "
        f"{names} on '{v}' on their own, and the effect measured across all groups gives "
        f"this contrast the information of only {k:.1f} row(s), below the {_MIN_GROUP_ROWS} "
        f"this module treats as a minimum, so {keeps}"
    )


def _little_information_sentence(t: str, g: str, names: str, v: str, k: float) -> str:
    """A measured contrast whose slopes taken from every group give it the information of
    fewer than ``_SMALL_GROUP_ROWS`` rows, the line of the small-group note (5.4 rows: an
    'Asian' total effect with an sd of 0.594 over 100 seeds, truth 1.0)."""
    return (
        f"Little information: the rows where '{t}' is {g} do not show the effect of {names} "
        f"on '{v}' on their own, and the effect measured across all groups gives this "
        f"contrast the information of only {k:.1f} row(s); no interval is given, and an "
        f"effect resting on so little can be far from the true one."
    )


def _reference_island_sentence(t: str, r: str, values: str, c: str) -> str:
    """The reference group's rows are the only rows that hold some values of a column, so
    every contrast with it is refused; ``r`` as the sentence prints it."""
    return (
        f"The rows where '{t}' is {r} are the only rows that hold {values} for '{c}', so no "
        f"group can be told apart from the reference group {r} there; another reference group "
        f"may measure the contrasts between the other groups."
    )


#: Rows below which a measured contrast carries a note on its spread.
_SMALL_GROUP_ROWS = 30


def _small_group_sentence(t: str, g: str, r: str, n_g: int, n_r: int) -> str:
    """A measured contrast of a group or a reference of fewer than ``_SMALL_GROUP_ROWS``
    rows: its effects spread widely (a group of 8 among 1500 rows: a total effect with an
    sd of 0.830 over 200 seeds, for a truth of 1.22), and no interval is reported."""
    return (
        f"Small group: {g} of '{t}' has {n_g} row(s) and the reference group {r} has {n_r}; no "
        f"interval is given, and an effect measured on so few rows can be far from the true one."
    )


def _reference_direct_sentence(t: str, m: str, r: str) -> str:
    """A reported direct effect holds the mediator at its value in the reference group, so
    with another reference group it can differ, even when the mediator acts alike in every
    group (by up to 0.159 between two groups swapped, on data with no interaction)."""
    return (
        f"The direct effect holds '{m}' at its value where '{t}' is {r}; held at its value "
        f"in another group, it can differ."
    )


def _each_row_direct_sentence(m: str) -> str:
    """A reported direct effect of an attribute that holds three numbers or more."""
    return f"The direct effect holds '{m}' at the value each row holds."


def _straight_line_sentence(what: str) -> str:
    """What every fit assumes: ``what`` is "'Y' and 'M'" for a decomposition, "'Y'" for
    the stress tests."""
    return f"The fits take {what} to change along a straight line in each variable held equal."


def _step_sentence(t: str) -> str:
    """The step an effect of an attribute of three numbers or more is for."""
    return (
        f"Each effect of '{t}' is the change in the outcome for one step up in '{t}', averaged "
        f"over the rows; the fits take it to change along a straight line in '{t}'."
    )


def _total_not_identified_sentence(t: str, g: str, r: str, held: str, names: str) -> str:
    """A total effect the data cannot estimate while the direct effect is measured: the
    placeholders are those of :func:`_not_identified_sentence`, for a column only the
    total-effect fit holds equal."""
    return (
        f"The total effect is not identified for this contrast: every row where '{t}' is {g} "
        f"holds {held}, and no row where '{t}' is {r} holds the same, so in these rows the "
        f"total effect of '{t}' cannot be told apart from the effect of {names}. Only the "
        f"direct effect is reported."
    )


def _split_not_identified_sentence(t: str, g: str, r: str, held: str, names: str) -> str:
    """A direct effect the data cannot estimate while the total effect is measured: the
    placeholders are those of :func:`_not_identified_sentence`, for the columns the
    direct-effect fit holds equal (the mediator among them)."""
    return (
        f"The direct and indirect split is not identified for this contrast: every row "
        f"where '{t}' is {g} holds {held}, and no row where '{t}' is {r} holds the same, "
        f"so in these rows the direct effect of '{t}' cannot be told apart from the effect "
        f"of {names}. Only the total effect is reported."
    )


def _mediator_unknown_sentence(t: str, r: str, m: str, names: str) -> str:
    """A direct effect the rows cannot average over every row: the reference's rows do
    not show the mediator at values of ``names`` that only other rows hold, and no row
    shows how those columns act on it."""
    return (
        f"The direct and indirect split is not identified for this contrast: the rows where "
        f"'{t}' is {r} do not show what '{m}' would be in that group at the values of {names} "
        f"that other rows hold, so the direct effect cannot be averaged over every row. Only "
        f"the total effect is reported."
    )


def _whole_numbers_sentence(t: str, values: List[int]) -> str:
    """An attribute that holds only a few whole numbers, which may be codes for groups."""
    shown = [str(v) for v in values]
    extra = len(shown) - _LISTED
    if extra > 0:
        listing = ", ".join(shown[:_LISTED]) + f" and {extra} more"
    else:
        listing = ", ".join(shown[:-1]) + f" and {shown[-1]}"
    return (
        f"'{t}' holds only the {len(values)} whole numbers {listing}, so it is read as a "
        f"quantity and each effect is the change in the outcome for one step up in '{t}'. If "
        f"these numbers are codes for groups, store '{t}' as text: each group is then "
        f"compared with a reference group."
    )


def _whole_numbers_note(s: pd.Series, t: str) -> Optional[str]:
    """The note of :func:`_whole_numbers_sentence` for a column of 3 to ``_MAX_GROUPS``
    whole numbers (a 0/1 column needs none: one step is its contrast), else None."""
    values = pd.to_numeric(s, errors="coerce").dropna()
    distinct = sorted(set(values.tolist()))
    if not 3 <= len(distinct) <= _MAX_GROUPS:
        return None
    if not all(float(v).is_integer() for v in distinct):
        return None
    return _whole_numbers_sentence(t, [int(v) for v in distinct])


def _quantity_reference_sentence(t: str, value: str) -> str:
    return (
        f"The reference group {value!r} named for '{t}' is not used: '{t}' holds numbers, "
        f"so it is read as a quantity and each effect is the change in the outcome for "
        f"one step up in '{t}'."
    )
