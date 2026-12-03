"""The public CHANGELOG ships no merge-conflict markers.

On 23 Nov 2026 a stray "||||||| parent of ..." line from a conflicted merge
reached main and passed the changelog check, which reads only whether an
entry exists. This test fails the day a marker line lands again.
"""

import re
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
MARKER = re.compile(r"^(<<<<<<<|\|\|\|\|\|\|\||=======|>>>>>>>)( |$)", re.MULTILINE)


def test_changelog_has_no_conflict_markers():
    text = CHANGELOG.read_text(encoding="utf-8")
    hits = [m.group(0) for m in MARKER.finditer(text)]
    assert hits == [], f"conflict markers in CHANGELOG.md: {hits}"
