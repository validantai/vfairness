"""How the CI/CD surfaces read a label or prediction column before counting it.

One reading for the three entry points that compute default metrics from raw
columns (``ModelFairnessGate.evaluate``, ``BiasMonitor.log_batch`` and
``FairnessTestSuite``), so a column one of them refuses is never counted by
another. P2 audit, 2026-11-29: the gate counted ``== 1`` over probability scores
and approved a parity gap of 0.0, while the monitor and the test suite took
``np.mean`` of the same scores and published a mean-score gap as
``demographic_parity_difference``; a ``"1"``/``"0"`` string column measured 0.0 on
the gate and raised TypeError on the other two.
"""

from typing import Any, List, Optional, Tuple

import numpy as np


def labels_as_numbers(values: Any, n_rows: int) -> np.ndarray:
    """A label or prediction column as float64, NaN where a row holds no number.

    The reading the metric layer applies (``handle_missing_values`` casts with
    ``astype(float)``) and the monitoring tracker applies
    (``pd.to_numeric(errors="coerce")``): a boolean is 0 or 1, a numeric string such
    as ``"1"`` is the number it spells, and anything else (``"yes"``, None, NaN) is
    no number at all. ``None`` for the whole column is a column of NaN.
    """
    if values is None:
        return np.full(n_rows, np.nan)
    arr = np.asarray(values).reshape(-1)
    if arr.dtype.kind in "biuf":
        return arr.astype("float64")
    import pandas as pd

    # Re-read as objects: np.asarray turned a list mixing booleans and strings
    # into text, so True became "True", no number, and a 0/1 column was refused.
    arr = np.asarray(values, dtype=object).reshape(-1)
    return pd.to_numeric(pd.Series(arr, dtype=object), errors="coerce").to_numpy(
        dtype="float64", na_value=np.nan
    )


def non_binary_problem(raw: Any, numbers: np.ndarray, name: str) -> Optional[str]:
    """Why ``numbers`` is not a column of 0/1 values, or None when every row is."""
    # Asked first: a missing y_pred is read as zero rows, and zero rows hold no
    # row that is not 0 or 1, so it was reported readable.
    if raw is None:
        return f"no {name} was supplied"
    bad = ~np.isin(numbers, (0.0, 1.0))
    n_bad = int(np.count_nonzero(bad))
    if n_bad == 0:
        return None
    raw_arr = np.asarray(raw, dtype=object).reshape(-1)
    examples: List[str] = []
    for value in raw_arr[bad][:1000]:
        shown = repr(value.item() if isinstance(value, np.generic) else value)
        if shown not in examples:
            examples.append(shown)
        if len(examples) == 3:
            break
    return (
        f"{name} holds {n_bad} of {numbers.size} row(s) that are not a 0 or 1 "
        f"(for example {', '.join(examples)})"
    )


#: Appended to a y_pred problem: why a selection rate cannot be read off it.
PREDICTION_CONSEQUENCE = (
    "a selection rate counts 0/1 decisions, so a probability score has to be "
    "thresholded into decisions first, and a row with no decision cannot be counted "
    "either way"
)
#: Appended to a y_true problem: why a label-conditioned rate cannot be read off it.
LABEL_CONSEQUENCE = (
    "a row with no 0/1 label belongs to neither the positive nor the negative arm, so "
    "a rate conditioned on the label would be computed over the labelled rows only "
    "and published as the group's"
)


def _shape_problem(values: Any, name: str) -> Optional[str]:
    """Why ``values`` is not one value per row, or None when it is.

    One value per row is a positive rule: a scalar, a 1-D array, or an array whose
    axes are all of length 1 but one, which is a 1-D column written as a column
    vector (n, 1), a row vector (1, n) or with more singleton axes, (n, 1, 1).
    Anything with two axes longer than 1 is not: ``reshape(-1)`` turned a (400, 2)
    ``predict_proba`` output into 800 "rows", and the gate and the monitor raised a
    bare IndexError against a 400-row group column (G2 consolidation, 2026-12-01).
    The first version of this rule asked only the axes after the first, so a
    (1, 400) row vector of 0/1 decisions, which the three callers measured before,
    was refused as one row and raised IndexError again (G2-R2, 2026-12-01).
    """
    if values is None:
        return None
    shape = tuple(int(d) for d in np.shape(values))
    if sum(1 for d in shape if d != 1) <= 1:
        return None
    return (
        f"{name} has shape {shape}, not one value per row (a "
        "predict_proba matrix has to be cut to its positive-class column and "
        "thresholded first)"
    )


def read_binary_columns(
    y_true: Any, y_pred: Any, n_rows: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, Optional[str], Optional[str]]:
    """Both columns as numbers, and why each cannot be counted as 0/1, if it cannot.

    Every row or none: one row that is not 0 or 1 makes the whole column a problem,
    because a rate over the rows that happen to be readable is a rate for a
    population nobody chose (the tracker's ``_unlabelled_rows`` rule).

    Args:
        n_rows: the row count of the group column the caller counts against. A
            column refused for its shape is read as that many NaN rows, so a
            caller's row mask always fits it.

    Returns:
        ``(y_true, y_pred, label_problem, prediction_problem)``: both columns as
        float64 (NaN where a row holds no number), and a sentence for each column
        that cannot be read, consequence included, or None.
    """
    # A column that is not one value per row is refused by name and read as a
    # column of NaN. Its own first axis is no row count: a (2, 400) matrix gave two
    # NaN rows against 400 groups and the gate raised IndexError (G2-R2,
    # 2026-12-01), so the rows come from the caller's group column, else from the
    # other column when that one is readable.
    pred_shape = _shape_problem(y_pred, "y_pred")
    true_shape = _shape_problem(y_true, "y_true")
    readable_true = None if (true_shape or y_true is None) else np.size(y_true)
    if pred_shape:
        rows = n_rows if n_rows is not None else readable_true
        pred_numbers = np.full(int(np.shape(y_pred)[0] if rows is None else rows), np.nan)
    else:
        size = int(np.size(y_pred)) if y_pred is not None else 0
        pred_numbers = labels_as_numbers(y_pred, size)
    if true_shape:
        rows = n_rows if n_rows is not None else (None if pred_shape else pred_numbers.size)
        true_numbers = np.full(int(np.shape(y_true)[0] if rows is None else rows), np.nan)
    else:
        true_numbers = labels_as_numbers(y_true, pred_numbers.size)
    label_problem = true_shape or non_binary_problem(y_true, true_numbers, "y_true")
    pred_problem = pred_shape or non_binary_problem(y_pred, pred_numbers, "y_pred")
    return (
        true_numbers,
        pred_numbers,
        f"{label_problem}; {LABEL_CONSEQUENCE}" if label_problem else None,
        f"{pred_problem}; {PREDICTION_CONSEQUENCE}" if pred_problem else None,
    )


def row_count(values: Any) -> Optional[int]:
    """The rows of a group column (its first axis), or None when it has no axis."""
    shape = np.shape(values) if values is not None else ()
    return int(shape[0]) if shape else None
