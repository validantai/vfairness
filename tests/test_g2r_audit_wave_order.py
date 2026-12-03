"""The re-audit waves sit between the fixes they examined and the fixes after them.

Wave files are merged in file-name order and a later row wins. Each re-audit
(G2-R, then G2-R2, both 2026-12-01) confirmed units that an earlier fix wave had
recorded as audited false, so its file must sort AFTER every wave holding the
examined row, or the confirmation is read and then overwritten by the unaudited fix
row. A fix made after the re-audit must sort after it in turn, or the confirmation
of the OLD code would overwrite the fix row of the new code and publish a check
nobody made of it. Both directions are pinned here, for each re-audit file. The
same files also record the re-audit's OVERTURNED grades (audit_overturned true), so
the published overturn history counts them; a later fix supersedes those rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"

#: (re-audit file, its wave label, its batch prefix, the marker of the fix waves
#: made after it, a name that would sort before the rows it examined)
CASES = [
    (
        "surface-grading-2026-12-01-fix-g2-reaudit.json",
        "G2-R",
        "G2R-",
        "fix-g2r",
        "surface-grading-2026-12-01-audit-g2r.json",
    ),
    (
        "surface-grading-2026-12-01-fix-g2r-reaudit2.json",
        "G2-R2",
        "G2R2-",
        "fix-g2r2",
        "surface-grading-2026-12-01-audit-g2r2.json",
    ),
]
IDS = [c[1] for c in CASES]


def _items(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")).get("items") or {}


def _later_rows(order: list) -> dict:
    """unit -> the file name of the last wave holding it, in the merge order given."""
    last: dict = {}
    for name in order:
        for unit in _items(DOCS / name):
            last[unit] = name
    return last


def _order() -> list:
    return sorted(p.name for p in DOCS.glob("surface-grading-*.json"))


def _misplaced(order: list, name: str, later_fix: str) -> list:
    """Units of ``name`` whose winning row is neither that file nor a later fix."""
    last = _later_rows(order)
    out = []
    for unit in _items(DOCS / name):
        winner = last[unit]
        if winner == name:
            continue
        if order.index(winner) > order.index(name) and (
            later_fix in winner or (winner > name and _is_fix_wave(winner))
        ):
            # A fix made after the re-audit: its row must win. Recognised by the
            # round's marker in the name, or by the file declaring itself a fix wave:
            # the third round (fix-g2r3-*) and the integration's fix rows
            # (fix-g2-integrate*, 2026-12-03) came after this test was written and
            # carry neither marker. A declared fix wave counts only when its own
            # name sorts after the re-audit's, so the fix waves the re-audit
            # examined (fix-g2-01 to -16) never pass as later fixes.
            continue
        out.append((unit, winner))
    return out


def _is_fix_wave(name: str) -> bool:
    """Does the wave file declare itself a fix wave (top-level ``"wave": "G2-fix"``)?"""
    return json.loads((DOCS / name).read_text(encoding="utf-8")).get("wave") == "G2-fix"


def _present(name: str) -> bool:
    return (DOCS / name).exists()


@pytest.mark.parametrize("name,wave,batch,later_fix,early_name", CASES, ids=IDS)
def test_every_re_audit_row_is_the_row_that_counts(name, wave, batch, later_fix, early_name):
    if not _present(name):
        pytest.skip(f"no {wave} audit wave in this tree")
    order = _order()
    # Every fix wave made after the re-audit sorts after its file, so it wins.
    early = [n for n in order if later_fix in n and order.index(n) < order.index(name)]
    assert not early, f"{wave} fix waves sorting before the re-audit rows: {early}"
    misplaced = _misplaced(order, name, later_fix)
    assert not misplaced, (
        f"a {wave} re-audit row is overwritten by an EARLIER fix row, so the unit still "
        f"reads audited false: {misplaced[:5]}"
    )


@pytest.mark.parametrize("name,wave,batch,later_fix,early_name", CASES, ids=IDS)
def test_the_check_fails_when_the_file_sorts_before_the_fixes_it_examined(
    name, wave, batch, later_fix, early_name
):
    """The can-fail half: an audit-* name sorts before every fix wave and would lose
    to the unaudited rows it confirms."""
    if not _present(name):
        pytest.skip(f"no {wave} audit wave in this tree")
    order = sorted(_order(), key=lambda n: early_name if n == name else n)
    assert _misplaced(order, name, later_fix), "a re-audit sorted before its fix row was not caught"


@pytest.mark.parametrize("name,wave,batch,later_fix,early_name", CASES, ids=IDS)
def test_re_audit_rows_say_what_they_are(name, wave, batch, later_fix, early_name):
    if not _present(name):
        pytest.skip(f"no {wave} audit wave in this tree")
    for unit, rec in _items(DOCS / name).items():
        assert rec["audited"] is True and rec["wave"] == wave, unit
        assert rec["audit_batch"].startswith(batch), unit
        if rec["audit_overturned"]:
            # An overturn is recorded at the examiner's grade, beside the claimed one.
            assert rec["claimed_grade"] != rec["grade"], unit
            assert rec["grade_note"].startswith("Overturned on the"), unit
        else:
            assert rec["audit_overturned"] is False, unit
