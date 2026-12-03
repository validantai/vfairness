"""G2-R2 re-audit G2R2-05: necessity_record_status read placeholder records as complete.

The re-audit's repro (2026-12-01): a necessity record whose five free-text fields all
said 'N/A.' (or 'Not applicable.', 'TBD.', 'None.', 'Nil', 'n/a.', 'NA.', 'N / A',
'N/A - ', 'Unknown.', 'NaN.', 'null.', '#N/A!', 'none given', 'pending') and whose
deletion date lay in the future came back {'valid': True, 'reason': 'complete,
deletion date not passed'}. That record is the gate that lets inferred special-category
data be processed, so completeness nobody supplied was reported.

The rule was fixed at its shared source in G2-R2 fix 01 (free_text_is_absent reads the
text as its words), but only the helper was graded; this file pins the unit itself
against every spelling the re-audit named, end to end, with a healthy control.
"""

import datetime

import pytest

from vfairness.preprocessing.bias_detection.absent_attributes import (
    NECESSITY_FIELDS,
    necessity_record_status,
)

AS_OF = datetime.date(2026, 12, 1)

G2R2_05_SPELLINGS = [
    "N/A.",
    "Not applicable.",
    "TBD.",
    "None.",
    "Nil",
    "n/a.",
    "NA.",
    "N / A",
    "N/A - ",
    "Unknown.",
    "NaN.",
    "null.",
    "#N/A!",
    "none given",
    "pending",
]


def _healthy() -> dict:
    # The healthy record of tests/test_bias_g08_absent_attributes.py (RECORD).
    return {
        "purpose": "Detect indirect discrimination by ethnic origin in loan decisions",
        "why_other_data_insufficient": "Synthetic or anonymised data cannot show how real applicants were treated",
        "pseudonymisation": "Joined on a keyed hash of the applicant number; names never supplied",
        "access": "The analysis engine only; no person at the deploying organisation",
        "retention": "Until the audit report is signed off",
        "deletion_date": "2099-06-30",
    }


def _text_fields() -> list:
    return [f for f in NECESSITY_FIELDS if f != "deletion_date"]


def test_the_healthy_record_has_every_field():
    assert set(_healthy()) == set(NECESSITY_FIELDS)


@pytest.mark.parametrize("text", G2R2_05_SPELLINGS)
def test_a_record_of_one_placeholder_in_every_text_field_is_not_complete(text):
    record = {**_healthy(), **{f: text for f in _text_fields()}}
    r = necessity_record_status(record, as_of=AS_OF)
    assert r["valid"] is False
    assert r["missing"] == _text_fields()


@pytest.mark.parametrize(
    "field", ["purpose", "why_other_data_insufficient", "pseudonymisation", "access", "retention"]
)
@pytest.mark.parametrize("text", ["N/A.", "pending", "#N/A!", "N / A"])
def test_one_placeholder_field_alone_is_named_missing(field, text):
    r = necessity_record_status({**_healthy(), field: text}, as_of=AS_OF)
    assert r["valid"] is False
    assert r["missing"] == [field]


def test_control_the_healthy_record_is_valid():
    r = necessity_record_status(_healthy(), as_of=AS_OF)
    assert r["valid"] is True
    assert r["missing"] == []
    assert r["reason"] == "complete, deletion date not passed"


@pytest.mark.parametrize(
    "written",
    [
        "None of the applicants is scored on it",
        "Pending review board approval of 2026-11-02",
        "NA region office",
        "Unknown-origin records excluded",
    ],
)
def test_control_text_that_contains_a_placeholder_word_is_written(written):
    r = necessity_record_status({**_healthy(), "purpose": written}, as_of=AS_OF)
    assert r["valid"] is True
    assert r["missing"] == []
