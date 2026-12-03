"""Row identifiers: refused by the proxy scans, with a reason, never measured.

A row id or a row number says which row it is, not anything about the person
in it. Measured 2026-11-01 on a 40-row recruitment sample sorted by gender:
``compute_feature_correlations`` reported the integer ``id`` column at -0.866
against gender and ``identify_proxy_features`` ranked it first, risk "high",
above every real feature. The association is the file's sort order. An
identifier can also be the middle link of a proxy chain (any column that drifts
with row order "reaches" gender through ``id``).

Text identifiers were already refused: a column whose every value is distinct
text makes the correlation ratio and Cramer's V 1.0 by arithmetic, and the
scans report it as could not measure. A NUMBER is different, because a numeric
id against a two-group attribute is a perfectly computable point-biserial
correlation, so it went through as a finding. This module names those columns
so the scans can refuse them through the same could-not-measure channels they
already use (a NaN cell, ``not_assessable``, ``pairs_not_computed``), each with
its reason. A column is never dropped in silence: the library's rule is that an
identifier-shaped column must leave a trace, because a strong proxy can look
like one. A model that uses a row identifier as an input can learn the sort
order; that is a question about the model's inputs, and the reason says so.

The rule is deliberately narrow, so real features are not refused:

* a column NAMED as an identifier (a whole word ``id``, ``uuid``, ``guid``,
  ``identifier``, ``idx``, ``index``, ``rowid``, ``rownum``) with at least 90%
  distinct values. A ``department_id`` with five values is a category and can
  carry real proxy risk, so it stays in;
* an unnamed column of whole numbers, every value distinct (at least 10 rows),
  stepping by one and the same amount from row to row: a row number (1, 2, 3,
  ...). A whole-number feature the file happens to be sorted by (a salary) does
  not step evenly and stays in; decimal numbers always stay in.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from vfairness._names import name_tokens

__all__ = ["identifier_columns"]

_ID_NAME_TOKENS = frozenset({"id", "uuid", "guid", "identifier", "idx", "index", "rowid", "rownum"})
_NAMED_ID_MIN_DISTINCT_SHARE = 0.9
_ROW_NUMBER_MIN_ROWS = 10

_MODEL_INPUT_CAVEAT = (
    " Not measured as a proxy. If your model uses this column as an input, check "
    "that separately: a model can learn the order of the rows."
)


def identifier_columns(
    df: pd.DataFrame, columns: Optional[Iterable[object]] = None
) -> Dict[str, str]:
    """Return ``{column: reason}`` for the columns of ``df`` that identify rows.

    Args:
        df: The frame the scan reads.
        columns: The candidate columns; every column of ``df`` when None.

    Returns:
        A dict from each identifier column to one sentence saying why it was
        judged an identifier. Empty when none is.
    """
    found: Dict[str, str] = {}
    for col in df.columns if columns is None else columns:
        if col not in df.columns:
            continue
        series = df[col]
        if isinstance(series, pd.DataFrame):
            # A duplicated column label: not a single column to judge.
            continue
        values = series.dropna()
        n = len(values)
        if n < 2:
            continue
        try:
            distinct = int(values.nunique())
        except TypeError:
            # Unhashable cells (lists, dicts): not an identifier by this rule.
            continue
        share = distinct / n
        if name_tokens(col) & _ID_NAME_TOKENS and share >= _NAMED_ID_MIN_DISTINCT_SHARE:
            found[str(col)] = (
                f"identifier: named as one, and {share:.0%} of its {n} values are distinct, "
                "so it names rows rather than describing people." + _MODEL_INPUT_CAVEAT
            )
            continue
        if distinct != n or n < _ROW_NUMBER_MIN_ROWS or pd.api.types.is_bool_dtype(series):
            continue
        if not (pd.api.types.is_integer_dtype(series) or _whole_numbers(values)):
            continue
        if _even_steps(values):
            found[str(col)] = (
                f"identifier: whole numbers, all {n} distinct, stepping evenly from row to "
                "row (a row number), so it names rows rather than describing people."
                + _MODEL_INPUT_CAVEAT
            )
    return found


def _even_steps(values: pd.Series) -> bool:
    """True when consecutive values differ by one and the same non-zero amount."""
    steps = np.diff(values.to_numpy(dtype=float))
    return bool(steps.size and steps[0] != 0 and np.all(steps == steps[0]))


def _whole_numbers(values: pd.Series) -> bool:
    """True for a float column whose every value is a whole number (ids read from CSV)."""
    if not pd.api.types.is_float_dtype(values):
        return False
    arr = values.to_numpy(dtype=float)
    return bool(np.all(np.isfinite(arr)) and np.all(arr == np.floor(arr)))
