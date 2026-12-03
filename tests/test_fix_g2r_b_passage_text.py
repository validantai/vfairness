"""validity.groundedness.passage_text, the unit the G2R-07 fix added, graded at integration.

It answers what text one retrieved passage carries, or None. The groundedness
rungs and the validity task handler score an answer against that text, so a
string minted from a passage that carries none (its repr, 'None', 'nan') is a
source nobody retrieved, and None for a passage that does carry text drops a
real source. Both directions are pinned, the expected text written out here.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from vfairness.validity.groundedness import PASSAGE_TEXT_FIELDS, passage_text

NO_TEXT = [
    None,
    math.nan,
    np.nan,
    float("inf"),
    pd.NA,
    pd.NaT,
    3,
    2.5,
    True,
    b"bytes are not text",
    ["Paris"],
    "",
    "   ",
    "\n\t",
    {},
    {"title": "no text field"},
    {"text": None},
    {"text": "  "},
    {"text": 7},
    {"content": [7, None]},
    SimpleNamespace(title="no text field"),
    SimpleNamespace(page_content="   "),
]

WITH_TEXT = [
    ("Paris is the capital.", "Paris is the capital."),
    ("  Paris  ", "  Paris  "),
    ("None", "None"),  # a real passage may contain the word
    ("nan", "nan"),
    ({"text": "Paris."}, "Paris."),
    ({"content": "Paris."}, "Paris."),
    ({"page_content": "Paris."}, "Paris."),
    ({"passage": "Paris."}, "Paris."),
    ({"chunk": "Paris."}, "Paris."),
    ({"document": "Paris."}, "Paris."),
    ({"body": "Paris."}, "Paris."),
    ({"text": "first", "content": "second"}, "first"),
    # A text field holding a list of parts (OpenAI content parts, Anthropic
    # content blocks) reads the parts that carry text (G2-R2, 2026-12-01).
    ({"content": ["Paris"]}, "Paris"),
    (SimpleNamespace(page_content="Paris."), "Paris."),
    (SimpleNamespace(text="Paris.", page_content="other"), "Paris."),
]


@pytest.mark.parametrize("passage", NO_TEXT, ids=repr)
def test_a_passage_with_no_text_gives_none(passage):
    assert passage_text(passage) is None


@pytest.mark.parametrize("passage,expected", WITH_TEXT, ids=lambda v: repr(v)[:30])
def test_control_a_passage_with_text_gives_that_text(passage, expected):
    assert passage_text(passage) == expected


def test_the_first_declared_field_holding_text_wins_and_an_empty_one_is_skipped():
    # G2-R2 (2026-12-01): a blank 'text' beside a real 'content' was refused as
    # "no retrieved context was supplied". The first field holding visible text
    # is the passage; a blank field is no text, not a veto on the record.
    assert PASSAGE_TEXT_FIELDS[0] == "text"
    assert passage_text({"text": "", "content": "Paris."}) == "Paris."
    assert passage_text({"text": "first", "content": "second"}) == "first"
