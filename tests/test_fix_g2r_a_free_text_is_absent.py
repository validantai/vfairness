"""_favourable.free_text_is_absent, the unit G2-R fix wave A added, graded at integration.

The helper decides whether a FREE-TEXT record field (a purpose, a legal basis, a
factor name) was left empty. Its callers refuse a record on True, so a False
for an empty field lets an unfilled record through as complete, and a True for
a real entry refuses a record that was filled in. Both directions are pinned,
with the expected answer written out here rather than read from the function.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from vfairness._favourable import free_text_is_absent, group_label_is_absent

# Nothing was written: no text at all, a blank, what str() or read_csv mints for
# an empty cell, a typed placeholder, and text with no letter or digit in it.
ABSENT = [
    None,
    math.nan,
    np.nan,
    pd.NA,
    7,
    2.5,
    "",
    "   ",
    "\t\n",
    "None",
    "nan",
    "NULL",
    "N/A",
    "n/a",
    "NA",
    " na ",
    "#N/A",
    "-NaN",
    "n.a.",
    "Not applicable",
    "not available",
    "TBD",
    "tba",
    "to be determined",
    "unknown",
    "TODO",
    "missing",
    "-",
    "?",
    "...",
    "--",
    "/",
]

# Something was written, however short: it must be read as an entry.
PRESENT = [
    "collective agreement, art. 4",
    "a",
    "7",
    "x1",
    "North America",
    "NAACP",
    "Nathan",
    "nanny",
    "known",
    "unknown factor",
    "n/a, see the contract",
    "Art. 6(1)(c) GDPR",
    "Zustimmung",
    "合同",
]


@pytest.mark.parametrize("value", ABSENT, ids=repr)
def test_an_empty_field_is_absent(value):
    assert free_text_is_absent(value) is True


@pytest.mark.parametrize("value", PRESENT, ids=repr)
def test_control_a_written_entry_is_present(value):
    assert free_text_is_absent(value) is False


@pytest.mark.parametrize("value", ["N/A", "NA", "n/a"])
def test_it_is_stricter_than_the_group_label_rule_exactly_where_it_says(value):
    # A group column keeps 'NA' (North America) as a label; a record field does not.
    assert group_label_is_absent(value) is False
    assert free_text_is_absent(value) is True


@pytest.mark.parametrize("value", [None, math.nan, "", "  ", "nan", "None", "null"])
def test_everything_the_group_label_rule_calls_absent_is_absent_here_too(value):
    assert group_label_is_absent(value) is True
    assert free_text_is_absent(value) is True
