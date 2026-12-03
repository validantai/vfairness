"""operations.cicd._labels.row_count, the unit G2R2-04 added, graded at integration.

The gate, the monitor and the test suite pass it to read_binary_columns as the
number of rows the labels must have. A count of 0 for a column with no axis
would be a measured "no rows" that nobody measured, and the number of cells of a
2-D column instead of its rows would ask the labels for the wrong length.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.cicd._labels import row_count


@pytest.mark.parametrize(
    "values,expected",
    [
        (["a", "b", "c"], 3),
        (("a", "b"), 2),
        (np.array([1, 0, 1, 1]), 4),
        (pd.Series(["x"] * 7), 7),
        (pd.DataFrame({"g": ["a", "b"], "h": [1, 2]}), 2),
        (np.zeros((5, 3)), 5),
        ([["a", 1], ["b", 2], ["c", 3]], 3),
        ([], 0),
        (np.array([]), 0),
        (pd.Series([], dtype=object), 0),
    ],
)
def test_the_rows_of_a_column_are_its_first_axis(values, expected):
    got = row_count(values)
    assert type(got) is int and got == expected


@pytest.mark.parametrize("values", [None, 3, 2.5, np.float64(1.0), "abc", np.array(4)])
def test_a_value_with_no_axis_has_no_row_count(values):
    assert row_count(values) is None
