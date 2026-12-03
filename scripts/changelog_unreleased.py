"""Render the changelog page's "Unreleased" section from CHANGELOG.md.

WHY THIS EXISTS. The section was typed by hand at the 0.2.0 cut and said "Nothing
yet on main". It still said so on 2026-11-30, when CHANGELOG.md carried 105
entries under its Unreleased heading on main, so the live page told readers that
nothing had changed since 0.2.0 across five weeks of fixes. A sentence about the
contents of another file goes stale the first time that file moves. This script
reads the Unreleased block of CHANGELOG.md and writes the section from it: the
lede (how many entries, the newest date, which tag they follow) and one line per
entry. Nothing in the two marked regions is typed by hand.

    python scripts/changelog_unreleased.py          rewrite the section
    python scripts/changelog_unreleased.py --check  exit 1 if the page is stale

An empty Unreleased block renders "Nothing yet", which is then true. So does a
CHANGELOG right after a cut: the release turns the Unreleased heading into its own
dated heading, so the file has no Unreleased heading and its top version heading
is that release, and nothing has been merged after its tag. A CHANGELOG the script
cannot read (no Unreleased heading and no dated release on top, or an Unreleased
heading with no released heading after it) is a refusal, never an empty section:
an empty section reads as "no changes".
"""

from __future__ import annotations

import argparse
import datetime as _dt
import html
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGELOG.md"
PAGE = ROOT / "docs" / "site" / "concepts" / "changelog.html"

LEDE = ("<!--unreleased-lede-->", "<!--/unreleased-lede-->")
BODY = ("<!--unreleased-body-->", "<!--/unreleased-body-->")

_UNRELEASED = re.compile(r"^## Unreleased\b.*$", re.M)
_RELEASED = re.compile(r"^## \[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})\s*$", re.M)
_TOP = re.compile(r"^## ", re.M)
_ENTRY = re.compile(r"^### (.+?)\s*$")
_GROUP = re.compile(r"^#### (\w+)")
_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})\)\s*$")
_CATS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security", "Performance")


@dataclass
class Entry:
    title: str
    date: str | None
    counts: dict = field(default_factory=dict)


def parse(text: str) -> tuple[str, str, list[Entry]]:
    """(last released version, its date, the Unreleased entries in file order)."""
    head = _UNRELEASED.search(text)
    if not head:
        # Right after a cut: the top version heading is the release just dated, and
        # nothing has been merged after its tag. Any other top heading is unreadable.
        top = _TOP.search(text)
        cut = _RELEASED.match(text, top.start()) if top else None
        if not cut:
            raise ValueError(
                "CHANGELOG.md has no '## Unreleased' heading, and its top version heading "
                "is not a dated '## [X.Y.Z] - YYYY-MM-DD' release"
            )
        return cut.group(1), cut.group(2), []
    rel = _RELEASED.search(text, head.end())
    if not rel:
        raise ValueError(
            "CHANGELOG.md has no dated '## [X.Y.Z] - YYYY-MM-DD' heading after Unreleased"
        )
    entries: list[Entry] = []
    group = None
    for line in text[head.end() : rel.start()].splitlines():
        m = _ENTRY.match(line)
        if m:
            title = m.group(1)
            d = _DATE.search(title)
            # The date sits in the heading's closing parenthesis, sometimes after a
            # work-item id ("(G-08, 2026-11-23)"); the parenthesis is dropped from
            # the title only when it holds nothing but the date.
            title = re.sub(r"\s*\(\d{4}-\d{2}-\d{2}\)\s*$", "", title)
            entries.append(Entry(title=title, date=d.group(1) if d else None))
            group = None
            continue
        g = _GROUP.match(line)
        if g and entries:
            group = g.group(1).capitalize()
            continue
        if line.startswith("- ") and entries and group:
            entries[-1].counts[group] = entries[-1].counts.get(group, 0) + 1
    return rel.group(1), rel.group(2), entries


def _inline(text: str) -> str:
    """Escape, then turn `code` spans into <code>, the only markup the titles use."""
    parts = text.split("`")
    out = []
    for i, part in enumerate(parts):
        esc = html.escape(part, quote=False)
        out.append(f"<code>{esc}</code>" if i % 2 else esc)
    if len(parts) % 2 == 0:  # an unpaired backtick: keep it literal
        return html.escape(text, quote=False)
    return "".join(out)


def _human(d: str | None) -> str:
    if not d:
        return "undated"
    day = _dt.date.fromisoformat(d)
    return f"{day.day} {day.strftime('%b %Y')}"


def _counts(counts: dict) -> str:
    return ", ".join(f"{counts[c]} {c}" for c in _CATS if counts.get(c))


def render(version: str, entries: list[Entry]) -> tuple[str, str]:
    tag = f"<code>v{version}</code>"
    if not entries:
        lede = (
            f"Changes merged after the {tag} tag. Nothing yet: everything merged before "
            f"the tag is in {version}, below. This section is generated from "
            f"<code>CHANGELOG.md</code>, which lists no entry after that tag."
        )
        return lede, '<p class="rel-note">Nothing yet.</p>'
    dated = [e.date for e in entries if e.date]
    newest = max(dated) if dated else None
    total: dict = {}
    for e in entries:
        for c, n in e.counts.items():
            total[c] = total.get(c, 0) + n
    n = len(entries)
    lede = (
        f"Changes merged after the {tag} tag. They are not in the {version} package on "
        f"PyPI and ship with the next version. <code>CHANGELOG.md</code> lists {n} "
        f"{'entry' if n == 1 else 'entries'} here"
        + (f", the newest dated {_human(newest)}" if newest else "")
        + (f" ({_counts(total)})" if total else "")
        + ". This section is generated from that file."
    )
    # Newest first by the date in each heading, stable within a day so entries of
    # one day keep the file's order; an undated heading goes last rather than
    # being given a date it does not carry.
    ordered = sorted(entries, key=lambda e: e.date or "", reverse=True)
    rows = []
    for e in ordered:
        meta = _human(e.date)
        if e.counts:
            meta += f" &middot; {_counts(e.counts)}"
        rows.append(
            '<div class="change-entry">'
            f'<div class="change-entry-title">{_inline(e.title)}</div>'
            f'<div class="change-entry-desc">{meta}</div>'
            "</div>"
        )
    body = (
        '<p class="rel-note">The headings under <code>## Unreleased</code> in '
        "<code>CHANGELOG.md</code>, newest first. The file has every change in full.</p>\n"
        + "\n".join(rows)
    )
    return lede, body


def _replace(page: str, markers: tuple[str, str], content: str) -> str:
    start, end = markers
    i, j = page.find(start), page.find(end)
    if i < 0 or j < i:
        raise ValueError(f"the changelog page has no {start} ... {end} region")
    return page[: i + len(start)] + content + page[j:]


def build(changelog: str, page: str) -> str:
    version, _date, entries = parse(changelog)
    lede, body = render(version, entries)
    return _replace(_replace(page, LEDE, lede), BODY, body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the page is stale")
    args = ap.parse_args()
    page = PAGE.read_text(encoding="utf-8")
    try:
        new = build(CHANGELOG.read_text(encoding="utf-8"), page)
    except ValueError as exc:
        print(f"could not render the Unreleased section: {exc}", file=sys.stderr)
        return 1
    if new == page:
        print("changelog page Unreleased section is current")
        return 0
    if args.check:
        print(
            "STALE: docs/site/concepts/changelog.html Unreleased section; run scripts/changelog_unreleased.py"
        )
        return 1
    PAGE.write_text(new, encoding="utf-8")
    print("rewrote the Unreleased section of docs/site/concepts/changelog.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
