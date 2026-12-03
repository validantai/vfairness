"""The changelog page's Unreleased section must follow CHANGELOG.md.

It was typed by hand at the 0.2.0 cut and still read "Nothing yet on main" on
2026-11-30, over 105 Unreleased entries on main. scripts/changelog_unreleased.py
now writes it from the file; these tests hold the page to the file and prove the
renderer moves when the data moves.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "changelog_unreleased.py"


def _mod():
    spec = importlib.util.spec_from_file_location("_changelog_unreleased", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _changelog(*entries: str, version: str = "0.4.0", date: str = "2027-02-03") -> str:
    body = "\n".join(entries)
    return (
        "# Changelog\n\n## Unreleased (on main, after the tag)\n\nNot in the package.\n\n"
        f"{body}\n## [{version}] - {date}\n\n### Old\n\n#### Fixed\n\n- an old fix\n"
    )


_A = "### First `thing` fixed (2027-03-01)\n\n#### Fixed\n\n- one\n  continued\n- two\n"
_B = "### Second (G-08, 2027-03-09)\n\n#### Added\n\n- new\n\n#### Fixed\n\n- three\n"
_C = "### Third (2027-02-20)\n\n#### Changed\n\n- moved\n"
_PAGE = (
    '<p class="rel-lede"><!--unreleased-lede-->old<!--/unreleased-lede--></p>\n'
    "<!--unreleased-body-->old<!--/unreleased-body-->\n"
)


def test_the_section_moves_with_the_changelog():
    m = _mod()
    one = m.build(_changelog(_A), _PAGE)
    three = m.build(_changelog(_A, _B, _C), _PAGE)
    # Counts and the newest date are derived, so each fixture gives its own.
    assert "lists 1 entry here, the newest dated 1 Mar 2027 (2 Fixed)" in one
    assert (
        "lists 3 entries here, the newest dated 9 Mar 2027 (1 Added, 1 Changed, 3 Fixed)" in three
    )
    # The tag is the last released heading, not a constant.
    assert "<code>v0.4.0</code>" in three and "0.4.0 package" in three
    assert "<code>v0.5.1</code>" in m.build(_changelog(_A, version="0.5.1"), _PAGE)
    # Newest first by the heading's date, whatever order the file uses.
    assert three.index("Second") < three.index("First") < three.index("Third")
    # Backticks become code, the date-only parenthesis leaves the title, an id stays.
    assert "First <code>thing</code> fixed</div>" in three
    assert "Second (G-08, 2027-03-09)" in three
    # A continuation line is not a second bullet, and the released block is not counted.
    assert "an old fix" not in three and "Old" not in three


def test_an_empty_block_says_nothing_yet_and_nothing_else():
    m = _mod()
    page = m.build(_changelog(), _PAGE)
    assert "Nothing yet" in page and "entries here" not in page


def test_right_after_a_cut_the_section_says_nothing_yet_after_that_tag():
    # The cut turns the Unreleased heading into the release's dated heading, so the
    # file has no Unreleased heading and its top version heading is that release.
    m = _mod()
    cut = "# Changelog\n\n## [0.4.0] - 2027-02-03\n\n### Old\n\n#### Fixed\n\n- an old fix\n"
    page = m.build(cut, _PAGE)
    assert "Nothing yet" in page and "entries here" not in page
    assert "<code>v0.4.0</code>" in page and "an old fix" not in page
    assert "<code>v0.5.1</code>" in m.build(cut.replace("0.4.0", "0.5.1"), _PAGE)


def test_an_unreadable_changelog_is_refused_not_rendered_empty():
    m = _mod()
    # No Unreleased heading, and the top version heading is not a dated release.
    with pytest.raises(ValueError):
        m.build("# Changelog\n\n## [0.4.0] - UNRELEASED\n", _PAGE)
    with pytest.raises(ValueError):
        m.build("# Changelog\n\nNo version heading at all.\n", _PAGE)
    # An Unreleased heading with no released heading after it.
    with pytest.raises(ValueError):
        m.build("# Changelog\n\n## Unreleased\n\n### New (2027-03-01)\n", _PAGE)
    with pytest.raises(ValueError):
        m.build(_changelog(_A), "<p>a page without the markers</p>")


@pytest.mark.generated_file
def test_the_published_page_is_current():
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, cwd=ROOT
    )
    assert r.returncode == 0, r.stdout + r.stderr
