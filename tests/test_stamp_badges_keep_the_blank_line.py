"""The markdown badge stamper keeps the blank line after a table (2026-12-03).

Its row pattern ended in ``\\s*$`` under ``re.M``, which also matched the row's
line break; the replacement's ``rstrip()`` then dropped it. A table whose last row
named a code unit lost the blank line below it, and GitHub read the next paragraph
as one more table row: 26 places in docs/API_REFERENCE.md on 2026-12-03.
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "stamp_status_badges", ROOT / "scripts" / "stamp_status_badges.py"
)
stamp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stamp)

UNITS = {
    "vfairness.net.egress.GuardedSession": {
        "status": "CHECKED",
        "detail": "checked",
        "kind": "class",
    },
    "vfairness.net.egress.guarded_post": {
        "status": "NOT CHECKED",
        "detail": "not checked",
        "kind": "function",
    },
}

PAGE = (
    "| Name | What |\n"
    "|---|---|\n"
    "| `GuardedSession` | a session |\n"
    "| `guarded_post` | one request |\n"
    "\n"
    "What the guard enforces:\n"
)


def _stamped(text: str) -> str:
    return stamp._stamp_table_rows(text, UNITS, stamp.index_by_name(UNITS))


def test_the_blank_line_after_a_badged_last_row_survives():
    out = _stamped(PAGE)
    assert "**[Not checked]**" in out and "**[Checked]**" in out
    assert "|\n\nWhat the guard enforces:" in out


def test_stamping_twice_changes_nothing():
    once = _stamped(PAGE)
    assert _stamped(once) == once


def test_control_a_row_naming_no_unit_is_left_as_written():
    page = "| `nothing_here` | text |\n\nAfter.\n"
    assert _stamped(page) == page
