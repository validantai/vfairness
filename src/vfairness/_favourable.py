"""One rule for which outcome is favourable, shared by Pulse and bias detection.

WHY THIS MODULE EXISTS
----------------------
Three places decided which outcome label is the favourable one, each in its own
way:

* ``operations.pulse.orchestrator`` read a declared favourable value from
  ``inputs.decision_labels.favourable_values`` and refused undeclared text;
* ``preprocessing.bias_detection.statistical._test_categorical_disparity`` kept
  an inline list of favourable-looking words and read ``1`` as favourable
  whenever the labels were ``0`` and ``1``;
* ``statistical.detect_temporal_drift`` kept a second, shorter list of the same
  words (``_DECISION_TRUTHY``), so ``"accepted"`` was favourable in one function
  of the module and unreadable in the other.

The detector could not be told the answer at all, so an adverse outcome coded
``1`` (a default, a fraud flag, a reoffence) named the harmed group as the
favoured one while Pulse, on the same rows and with the same declaration, named
it correctly. This module holds the one word list and the one lookup, and both
callers use it.

Nothing here guesses. A declared value decides; without one, a recognised word
is used and the result says it was ASSUMED, and a label that is neither declared
nor recognised leaves the direction undetermined.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

__all__ = [
    "ABSENCE_SPELLINGS",
    "ASSUMED_ONE_FAVOURABLE",
    "DIRECTION_DECLARED",
    "FAVOURABLE_LABELS",
    "SELF_DESCRIBING_BINARY",
    "UNFAVOURABLE_LABELS",
    "absent_group_mask",
    "code_decision_column",
    "declared_favourable_value",
    "favourable_value_for",
    "free_text_is_absent",
    "group_label_is_absent",
    "name_text_is_absent",
    "normalise_label",
    "resolve_favourable_label",
]

#: Outcome words read as the favourable side when nothing was declared, compared
#: after :func:`normalise_label`. The union of the two lists this module replaced.
FAVOURABLE_LABELS = frozenset(
    {
        "1",
        "true",
        "yes",
        "y",
        "approved",
        "hired",
        "selected",
        "invite",
        "invited",
        "positive",
        "pass",
        "accept",
        "accepted",
        "qualified",
        "eligible",
    }
)

#: Outcome words read as the unfavourable side. ``detect_temporal_drift`` needs
#: both halves: a value in neither set is unreadable, never a rejection. Every
#: favourable word above has its opposite here, so widening one list cannot turn
#: the other side of the same column into unreadable rows.
UNFAVOURABLE_LABELS = frozenset(
    {
        "0",
        "false",
        "no",
        "n",
        "denied",
        "declined",
        "rejected",
        "reject",
        "not hired",
        "not selected",
        "not invited",
        "negative",
        "fail",
        "failed",
        "not accepted",
        "unqualified",
        "not qualified",
        "ineligible",
        "not eligible",
        "none",
    }
)

#: Text values whose meaning needs no declaration: (the value coded 0, the value
#: coded 1), compared after strip and lower case.
SELF_DESCRIBING_BINARY: Tuple[Tuple[str, str], ...] = (("0", "1"), ("false", "true"))

#: Text that ``str()`` mints for an absent value and a CSV export writes, after
#: strip and lower case. Such a label survives ``dropna`` as an ordinary group.
ABSENCE_SPELLINGS = frozenset({"", "none", "nan", "<na>", "nat", "null"})


def group_label_is_absent(value: Any) -> bool:
    """Is this group label NO VALUE? The package's one absence rule, per cell.

    ``pd.isna`` (``None``, ``nan``, ``pd.NA``, ``pd.NaT``) plus text that is
    blank or an :data:`ABSENCE_SPELLINGS` member after strip and lower case.
    It is the rule ``orchestrator.run_pulse`` excludes rows with and the bias
    detector counts unknown rows with, so the trace reader, the agent probe
    and the feedback-loop reader answer the question the same way.

    'NA' and 'N/A' ARE LABELS. 'NA' is a region (North America) and neither is
    what ``str()`` prints for an absent value, which is the line
    ``multi_agent.harness._label_not_recorded`` draws too. A container is a
    label, never absence (``pd.isna`` on it answers elementwise).
    """
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ABSENCE_SPELLINGS
    if isinstance(value, (list, tuple, set, dict, pd.Series, pd.DataFrame)):
        return False
    try:
        absent = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(absent) if getattr(absent, "ndim", 0) == 0 else False


#: Placeholders for "nothing written" in a FREE-TEXT record field (a purpose, a
#: legal basis, a justification), as PHRASES. Each is compared as its sequence of
#: words (:func:`_text_words`), never as a spelling, so the punctuation, brackets,
#: quotes, case and width it is typed in do not matter: 'N/A', 'n.a.', '(n/a)',
#: 'N / A.' and fullwidth 'Ｎ／Ａ' are all the words ('n', 'a'). The group-label
#: spellings, what pandas' read_csv reads as an empty cell ('N/A', 'NA', '#N/A',
#: '-1.#IND' and the rest of its default na_values), and the placeholders people
#: type into a form they have not filled in.
FREE_TEXT_PLACEHOLDERS = (
    "none",
    "nan",
    "na",
    "n a",
    "nat",
    "null",
    "nil",
    "undefined",
    "1 ind",
    "1 qnan",
    "not applicable",
    "not available",
    "not known",
    "not specified",
    "not stated",
    "not given",
    "not provided",
    "not reported",
    "not recorded",
    "none reported",
    "none recorded",
    "not set",
    "unset",
    "void",
    "redacted",
    "withheld",
    # The same words in the languages a record is often kept in.
    "unbekannt",
    "keine angabe",
    "nicht angegeben",
    "inconnu",
    "inconnue",
    "non renseigné",
    "non spécifié",
    "desconocido",
    "desconocida",
    "sconosciuto",
    "sconosciuta",
    "non specificato",
    "未知",
    "none given",
    "none provided",
    "none stated",
    "none specified",
    "unknown",
    "unspecified",
    "missing",
    "empty",
    "blank",
    "nothing",
    "pending",
    "placeholder",
    "tbd",
    "tba",
    "tbc",
    "to be determined",
    "to be decided",
    "to be defined",
    "to be confirmed",
    "to be announced",
    "to be added",
    "to be completed",
    "to be provided",
    "to follow",
    "todo",
    "to do",
    "fixme",
    "xx",
    "xxx",
    "xxxx",
)


def _text_words(text: str) -> Tuple[str, ...]:
    """The words of ``text``: runs of letters and digits after NFKC and case folding.

    NFKC reads fullwidth and compatibility forms as their plain letters ('Ｎ／Ａ'
    is 'N/A'), case folding is the Unicode lower case, and a format character
    (a zero-width space) is dropped before splitting so it cannot cut a word in
    two. Everything that is not a letter or digit separates words, which is what
    strips the surrounding brackets, quotes and trailing punctuation.
    """
    import re
    import unicodedata

    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


_PLACEHOLDER_WORDS = frozenset(_text_words(p) for p in FREE_TEXT_PLACEHOLDERS)
_LONGEST_PLACEHOLDER = max(len(p) for p in _PLACEHOLDER_WORDS)


def _only_placeholders(words: Tuple[str, ...]) -> bool:
    """True when ``words`` is wholly made of placeholder phrases ('N/A, TBD').

    A word sequence, not a substring test: 'None of the applicants' and 'TBC
    Bank' start with a placeholder and carry more words, so they are entries.
    """
    reachable = [True] + [False] * len(words)
    for i in range(len(words)):
        if not reachable[i]:
            continue
        for length in range(1, min(_LONGEST_PLACEHOLDER, len(words) - i) + 1):
            if words[i : i + length] in _PLACEHOLDER_WORDS:
                reachable[i + length] = True
    return reachable[len(words)]


def free_text_is_absent(value: Any, subject: Optional[str] = None) -> bool:
    """Is this FREE-TEXT record field empty? Stricter than a group label.

    'N/A' IS A LABEL IN A GROUP COLUMN AND AN EMPTY FIELD IN A RECORD (G2-R
    re-audit, 2026-12-01). :func:`group_label_is_absent` keeps 'NA' and 'N/A' as
    labels because a group column can hold North America; that reason does not
    carry over to a purpose or a legal basis written into a record, where 'N/A'
    means nothing was written, and pandas' read_csv reads it as an empty cell.

    NORMALISED BEFORE IT IS DECIDED (G2-R2 re-audit, 2026-12-01). The first rule
    compared the stripped text with a list of spellings, so '(none)', 'N/A.',
    'TBC', 'Nil' and fullwidth 'Ｎ／Ａ' read as written, and a necessity record of
    six such fields read valid and complete. The text is now read as its words
    (:func:`_text_words`), so the way a placeholder is typed does not matter.

    Absent here: a non-text value, text holding no letter or digit at all ('-',
    a long dash, '?', '...', a zero-width space), and text whose words are nothing but
    :data:`FREE_TEXT_PLACEHOLDERS` phrases. An entry that merely contains such a
    word ('None of the applicants qualified', 'TBC Bank') is written.

    THE FIELD'S OWN NAME IS NOT AN ENTRY (G2-R2 audit, 2026-12-01). 'unknown
    model', 'Model: N/A', 'model=unknown' and 'no model' passed as model names,
    and 'N/A (not reported)', 'TBC', 'unset' and 'unbekannt' did too. A caller
    that reads one kind of field passes its name as ``subject`` ('model'): a
    word of that name standing on its own, beside placeholders, is the label of
    the field rather than what was written in it, and 'no <subject>' says
    nothing was. A name joined to more text by a hyphen or underscore
    ('TBD-model', 'NA-model-1') is one identifier and is kept whole.
    """
    if not isinstance(value, str):
        return True
    words = _text_words(value)
    if not words or _only_placeholders(words):
        return True
    if not subject:
        return False
    import re
    import unicodedata

    name = _text_words(subject)
    text = unicodedata.normalize("NFKC", value)
    chunks = [_text_words(c) for c in re.split(r"[\s:=]+", text)]
    chunks = [c for c in chunks if c]
    kept: List[Tuple[str, ...]] = []
    dropped = False
    for chunk in chunks:
        if chunk == name:
            dropped = True
            if kept and kept[-1] in (("no",), ("kein",), ("aucun",), ("ningun",), ("nessun",)):
                kept[-1] = ("none",)
            continue
        kept.append(chunk)
    rest = tuple(w for c in kept for w in c)
    return dropped and bool(rest) and _only_placeholders(rest)


def name_text_is_absent(value: Any) -> bool:
    """Is this NAME (of a factor set, a region, a group) absent? Between the two rules.

    A NAME IS A LABEL, NOT A JUSTIFICATION (G2-R2 re-audit, 2026-12-01). A name
    only has to tell one thing from another, and 'NA' (North America, Namibia) or
    'EU' does that; the free-text rule refused 'NA' as a factor set name. A
    placeholder typed as a phrase or with punctuation ('N/A', '(none)', 'not
    applicable') names nothing, which the group-label rule would have accepted.
    Absent: a non-text value, anything :func:`group_label_is_absent` calls absent,
    and anything :func:`free_text_is_absent` calls absent EXCEPT a single bare word
    of letters and digits, which is a code ('NA', 'TBC').
    """
    if not isinstance(value, str) or group_label_is_absent(value):
        return True
    if not free_text_is_absent(value):
        return False
    import unicodedata

    text = "".join(
        ch for ch in unicodedata.normalize("NFKC", value) if unicodedata.category(ch) != "Cf"
    ).strip()
    words = _text_words(text)
    return not (len(words) == 1 and text.casefold() == words[0])


def absent_group_mask(series: pd.Series) -> pd.Series:
    """:func:`group_label_is_absent` over a column, as a boolean Series."""
    text = series.astype("string").str.strip().str.lower()
    return (series.isna() | text.isin(ABSENCE_SPELLINGS).fillna(False)).astype(bool)


#: ``direction_basis`` when the caller named the favourable outcome.
DIRECTION_DECLARED = "declared"
#: ``direction_basis`` for a 0/1 outcome read without a declaration.
ASSUMED_ONE_FAVOURABLE = "assumed: 1 is favourable"

#: The two codes read as favourable without a declaration, and the only labels
#: they may stand beside for that reading: 1 against 0, true against false.
_CODED_FAVOURABLE = frozenset({"1", "true"})
_CODED_UNFAVOURABLE = frozenset({"0", "false"})

_DECLARATION_KEYS = (
    "favourable_values",
    "favourableValues",
    "favorable_values",
    "favorableValues",
)


def normalise_label(value: Any) -> str:
    """A label as comparable text: ``1``, ``1.0``, ``"1"`` and ``True`` agree.

    A number with an integral value becomes its integer text, so a 0/1 column
    stored as float compares equal to a declaration of ``1``; anything else is
    stripped and lower-cased.

    TRUE IS 1 AND FALSE IS 0, as the line above promises, whether a boolean or
    the text "true" / "false". Booleans used to become "true" / "false", so
    ``True`` never agreed with ``1``: ``rank_intervals`` read every row of a
    boolean outcome as unfavourable under ``favourable_value=1`` and reported
    "the same outcome in every row" for groups at 30% and 60%, and a declaration
    of ``True`` on a 0/1 column was refused (2026-11-29).

    An integer, or text that is one, is read exactly. It went through float, so
    9007199254740992 and 9007199254740993 normalised to the same text and a
    declaration of one matched the other (2026-11-29).
    """
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        f = float(value)
        if math.isfinite(f) and f.is_integer():
            return str(int(f))
        return repr(f)
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return normalise_label(value.item())
    except ImportError:  # pragma: no cover - numpy is a core dependency
        pass
    text = str(value).strip()
    if text.lower() in ("true", "false"):
        return "1" if text.lower() == "true" else "0"
    try:
        return str(int(text))
    except ValueError:
        pass
    try:
        f = float(text)
    except ValueError:
        return text.lower()
    if math.isfinite(f) and f.is_integer():
        return str(int(f))
    return text.lower()


def favourable_value_for(mapping: Optional[Mapping[str, Any]], column: str) -> Tuple[bool, Any]:
    """The favourable value declared for ``column`` in a plain mapping.

    Returns ``(declared, value)``. No value is not a declaration: ``None``, and
    equally ``nan``, ``pd.NA`` and ``pd.NaT``, which is what a column of
    declarations read from a table holds where nothing was declared. A NaN used
    to come back declared, so Pulse coded the rows whose text was "nan" as the
    favourable outcome and ``higher_is_favourable={col: nan}`` read as a declared
    "higher is favourable" (2026-11-29). Text, even "nan", is a statement.
    """
    if not isinstance(mapping, Mapping) or column not in mapping:
        return False, None
    value = mapping[column]
    if value is None or (not isinstance(value, str) and group_label_is_absent(value)):
        return False, None
    return True, value


def declared_favourable_value(inputs: Dict[str, Any], column: str) -> Tuple[bool, Any]:
    """The favourable value declared for ``column`` in a Pulse-style input dict.

    Read from ``inputs["decision_labels"]["favourable_values"][column]``, the
    shape the platform's analyses send for a decision column. camelCase and the
    US spelling are accepted as the same key; nothing else is inferred.
    """
    dl = inputs.get("decision_labels") or inputs.get("decisionLabels") or {}
    if not isinstance(dl, dict):
        return False, None
    for key in _DECLARATION_KEYS:
        declared, value = favourable_value_for(dl.get(key), column)
        if declared:
            return True, value
    return False, None


def code_decision_column(
    series: pd.Series,
    column: str,
    inputs: Dict[str, Any],
    polarity: str,
    *,
    who: str = "Pulse",
    read_numeric_codes: bool = True,
) -> Tuple[Optional[pd.Series], Optional[Dict[str, Any]], Optional[str]]:
    """Code a decision (or label) column to 0/1 without guessing.

    Returns ``(coded, record, refusal)``:

    * boolean columns, and numeric columns (or text that parses as numbers)
      whose values are within 0/1 or have more than two distinct values, keep
      their numeric meaning (``coded`` None for a numeric column, the parsed
      numbers for text);
    * a numeric column with at most two distinct values that are not 0/1 (a
      1/2 or -1/1 code) is a code whose favourable side is not
      self-describing: it is coded from the declared favourable value, through
      :func:`resolve_favourable_label`, and refused by name without one.
      ``read_numeric_codes=False`` (an explicit continuous or rank output)
      keeps such a column numeric;
    * text whose values are 0/1 or true/false is coded by those values;
    * any other text is coded from the declared favourable value: that value
      is the favourable outcome and every other value the unfavourable one,
      written as 1/0 under ``positive_favorable`` and 0/1 under
      ``positive_unfavorable``, so a later polarity flip lands the favourable
      outcome on 1 either way. Missing cells stay missing.
    * undeclared, or declared with a value the column does not hold: ``refusal``
      says so by name. Nothing is guessed.

    ``record`` states the coding that was applied. ``who`` names the caller in
    the refusal sentence.
    """
    if series.dtype == bool:
        return None, None, None
    if pd.api.types.is_numeric_dtype(series):
        if read_numeric_codes:
            return _code_numeric_pair(series, series, column, inputs, polarity, who)
        return None, None, None
    present = series.dropna()
    text = present.astype("string").str.strip()
    if len(text) and pd.to_numeric(text, errors="coerce").notna().all():
        numeric = pd.to_numeric(series, errors="coerce")
        if read_numeric_codes:
            coded, record, refusal = _code_numeric_pair(
                numeric, series, column, inputs, polarity, who
            )
            if refusal or record is not None:
                return coded, record, refusal
        return numeric, None, None
    values = sorted({str(v) for v in text.unique()})
    low = series.astype("string").str.strip().str.lower()
    seen = set(low.dropna().unique())
    for zero, one in SELF_DESCRIBING_BINARY:
        if seen and seen <= {zero, one}:
            coded = (low == one).astype("float64").where(series.notna())
            record = {
                "column": column,
                "declared": False,
                "basis": f"the values are {zero}/{one}",
                "favourableValue": one,
            }
            return coded, record, None
    declared, fav = declared_favourable_value(inputs, column)
    shown = ", ".join(f"'{v}'" for v in values[:8]) + (", ..." if len(values) > 8 else "")
    if not declared:
        return (
            None,
            None,
            (
                f"The decision column '{column}' holds text values ({shown}), so {who} "
                "cannot tell which outcome is favourable, and it does not guess. "
                "Declare it in the Pulse inputs as "
                f"decision_labels.favourable_values['{column}'] (for example "
                f"'{values[0]}' or '{values[-1]}'), or provide '{column}' coded as 0 "
                "and 1."
            ),
        )
    fav_s = str(fav).strip()
    if fav_s not in values:
        return (
            None,
            None,
            (
                f"The favourable value declared for '{column}', '{fav_s}', is not one "
                f"of its values ({shown}), so the column cannot be coded. Declare one "
                f"of those values in decision_labels.favourable_values['{column}']."
            ),
        )
    is_fav = series.astype("string").str.strip() == fav_s
    fav_code, other_code = (0.0, 1.0) if polarity == "positive_unfavorable" else (1.0, 0.0)
    coded = is_fav.map({True: fav_code, False: other_code}).astype("float64")
    coded = coded.where(series.notna())
    counts = text.value_counts()
    record = {
        "column": column,
        "declared": True,
        "favourableValue": fav_s,
        "outcomePolarity": polarity,
        "coding": {v: int(fav_code if v == fav_s else other_code) for v in values},
        "rows": {v: int(counts.get(v, 0)) for v in values},
        "missing": int(series.isna().sum()),
    }
    return coded, record, None


def _code_numeric_pair(
    numeric: pd.Series,
    original: pd.Series,
    column: str,
    inputs: Dict[str, Any],
    polarity: str,
    who: str,
) -> Tuple[Optional[pd.Series], Optional[Dict[str, Any]], Optional[str]]:
    """Code a numeric column of at most two values other than 0/1, or pass.

    Returns ``(None, None, None)`` for a column this rule does not cover
    (within 0/1, more than two values, nothing recorded).

    A TWO-VALUED CODE IS NOT A SCORE (P2 audit, 2026-11-29). Pulse used to
    split such a column at its median with ``>=``, so on a 1/2 code (2 the
    approval) with approval under 50% every row sat at the median and read as
    approved: a 27% against 10% approval gap was published as "Within fairness
    budget" with both rates 1.0. Which code is favourable is read from the
    declaration through :func:`resolve_favourable_label`, which never assumes
    it for a code other than 0/1.
    """
    present = pd.to_numeric(numeric, errors="coerce").dropna()
    distinct = sorted({float(v) for v in present.unique() if math.isfinite(float(v))})
    if not distinct or set(distinct) <= {0.0, 1.0} or len(distinct) > 2:
        return None, None, None
    values = [normalise_label(v) for v in distinct]
    shown = ", ".join(f"'{v}'" for v in values)
    declared, fav = declared_favourable_value(inputs, column)
    if not declared:
        return (
            None,
            None,
            (
                f"The decision column '{column}' holds the codes {shown} rather than 0 "
                f"and 1, so {who} cannot tell which code is the favourable outcome, and "
                "it does not guess. Declare it in the Pulse inputs as "
                f"decision_labels.favourable_values['{column}'] (for example "
                f"'{values[0]}' or '{values[-1]}'), or provide '{column}' coded as 0 "
                "and 1."
            ),
        )
    label, basis, _reason = resolve_favourable_label(distinct, column, {column: fav})
    if label is None or basis != DIRECTION_DECLARED:
        return (
            None,
            None,
            (
                f"The favourable value declared for '{column}', '{str(fav).strip()}', is "
                f"not one of its values ({shown}), so the column cannot be coded. Declare "
                f"one of those values in decision_labels.favourable_values['{column}']."
            ),
        )
    num = pd.to_numeric(numeric, errors="coerce")
    is_fav = num == float(label)
    fav_code, other_code = (0.0, 1.0) if polarity == "positive_unfavorable" else (1.0, 0.0)
    coded = is_fav.map({True: fav_code, False: other_code}).astype("float64")
    coded = coded.where(num.notna())
    fav_text = normalise_label(label)
    record = {
        "column": column,
        "declared": True,
        "favourableValue": fav_text,
        "outcomePolarity": polarity,
        "coding": {v: int(fav_code if v == fav_text else other_code) for v in values},
        "rows": {normalise_label(v): int((num == v).sum()) for v in distinct},
        "missing": int(original.isna().sum()),
    }
    return coded, record, None


def resolve_favourable_label(
    labels: Sequence[Any],
    column: str,
    favourable_values: Optional[Mapping[str, Any]] = None,
    declare_with: Optional[str] = None,
) -> Tuple[Optional[Any], Optional[str], Optional[str]]:
    """Which of a binary outcome's two labels is the favourable one.

    Returns ``(label, direction_basis, reason)``:

    * a declaration in ``favourable_values[column]`` that matches one of the
      labels decides it, with basis ``"declared"``;
    * a declaration that matches neither label returns ``(None, None, reason)``:
      the caller's own statement contradicts the data, so nothing is assumed;
    * without a declaration, a label in :data:`FAVOURABLE_LABELS` is used and
      the basis says it was assumed (``"assumed: 1 is favourable"`` for a 0/1
      outcome, ``"assumed: 'approved' is favourable"`` otherwise); ``1`` and
      ``true`` are read so only beside ``0`` or ``false``, so a 1/2 or -1/1
      code returns ``(None, None, reason)`` asking for the declaration;
    * otherwise ``(None, None, reason)``: the direction is not determinable.

    ``favourable_values`` that is not a mapping (a bare label, a list) is
    refused by name. It used to read as no declaration at all, so
    ``favourable_values="denied"`` measured with "approved" favourable: the
    caller's own statement, inverted, under an "assumed" basis (2026-11-29).

    ``declare_with`` is how THE CALLER takes the declaration, for the refusal
    text that asks for one (for example ``"favourable_value=<the favourable
    label>"``); by default the text names ``favourable_values={column: ...}``.
    A caller whose parameter has another name passes it, or the reason tells
    the user to pass a keyword the function they called does not accept (G2
    audit, 2026-12-01: betting_fairness_audit, whose parameter is
    favourable_value).
    """
    labels = list(labels)
    ask = declare_with or f"favourable_values={{{column!r}: <the favourable label>}}"
    if favourable_values is not None and not isinstance(favourable_values, Mapping):
        return (
            None,
            None,
            (
                f"favourable_values must map each outcome column to its favourable label "
                f"(for example {{{column!r}: <label>}}); a "
                f"{type(favourable_values).__name__} was passed, so the declaration could "
                f"not be read and no direction is assumed in its place."
            ),
        )
    declared, value = favourable_value_for(favourable_values, column)
    if declared:
        want = normalise_label(value)
        matches = [lab for lab in labels if normalise_label(lab) == want]
        if len(matches) == 1:
            return matches[0], DIRECTION_DECLARED, None
        shown = ", ".join(repr(str(lab)) for lab in labels)
        return (
            None,
            None,
            (
                f"the favourable value declared for {column!r}, {value!r}, is not one of "
                f"its outcome labels ({shown}), so which group is favoured cannot be "
                f"settled from the declaration and is not guessed."
            ),
        )
    hits = [lab for lab in labels if normalise_label(lab) in FAVOURABLE_LABELS]
    others = [lab for lab in labels if lab not in hits]
    # A CODE IS READ ONLY AGAINST ITS OWN OPPOSITE (P2 audit, 2026-11-29). "1"
    # and "true" mean favourable only beside "0" and "false". Read beside any
    # other code, 1 is a category number: on 1/2 or -1/1 the assumption named
    # 1 favourable whatever the coding was, so where 2 (or -1) is the approval
    # every direction downstream was inverted and scan_subgroups confirmed the
    # wrong cell. Such a column is refused and favourable_values asked for.
    # A 1 WITH NO OPPOSITE AT ALL is a code too: all() over no other label is
    # True, so a column holding only 1 read "assumed: 1 is favourable" and the
    # betting monitor published selection rates of 1.0 for a stream that, on a
    # 1/2 code, nobody was selected in (2026-11-29).
    if (
        len(hits) == 1
        and normalise_label(hits[0]) in _CODED_FAVOURABLE
        and not (others and all(normalise_label(o) in _CODED_UNFAVOURABLE for o in others))
    ):
        shown = ", ".join(repr(str(lab)) for lab in labels)
        return (
            None,
            None,
            (
                f"the outcome labels of {column!r} ({shown}) are a code whose favourable "
                f"side is not self-describing: 1 means favourable only against 0, so it "
                f"is not assumed here. Pass {ask} to have this decided."
            ),
        )
    if len(hits) == 1 and all(normalise_label(o) not in FAVOURABLE_LABELS for o in others):
        lab = hits[0]
        basis = (
            ASSUMED_ONE_FAVOURABLE
            if normalise_label(lab) == "1"
            else f"assumed: {str(lab).strip()!r} is favourable"
        )
        return lab, basis, None
    shown = ", ".join(repr(str(lab)) for lab in labels)
    return (
        None,
        None,
        (
            f"neither outcome label ({shown}) is declared or recognisable as the "
            f"favourable one, so which group is privileged cannot be read off the data. "
            f"Pass {ask} to have this decided."
        ),
    )


def labels_in(values: Iterable[Any]) -> List[str]:
    """The normalised labels of ``values``, sorted, for messages."""
    return sorted({normalise_label(v) for v in values})
