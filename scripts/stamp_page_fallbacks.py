"""Write the build-time fallback figures on the docs pages from library-stats.json.

WHY THIS EXISTS. Several pages fill their headline figures from
docs/site/data/library-stats.json when the page script runs, and keep a literal
in the HTML for a reader whose browser does not run it, for search engines and
for docs/site/data/search-index.json, which is built from the HTML. Those
literals were typed once and never re-derived. On 2026-11-30 the Getting Started
tiles still read 475 functions, 392 classes, 691 methods and 1,558 units across
204 modules (the September surface) and the changelog page read "~141k lines
(v0.1.0)", while the file the script reads said 633, 416, 732, 1,781, 258 and
~229k. Anyone who did not run the script, and the site search, met the old
surface. This script writes every such literal from the same file and with the
same formatting as the page script, so the fallback and the live figure agree.

    python scripts/stamp_page_fallbacks.py          rewrite the literals
    python scripts/stamp_page_fallbacks.py --check  exit 1 if any is stale

A figure the stats file does not carry is left as it is and named in the
output: the page script would also keep the literal in that case, and a guessed
replacement would be a number nobody measured.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs" / "site"
STATS = SITE / "data" / "library-stats.json"


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def _num(n):
    """Number.prototype.toLocaleString() in en-US for an integer: 1,781."""
    return f"{n:,}" if isinstance(n, int) and not isinstance(n, bool) else None


def _raw(n):
    """What textContent shows for a bare JS number."""
    if isinstance(n, bool) or n is None:
        return None
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    return str(n)


def _loc(s):
    loc = _get(s, "kpis", "size", "lines_of_code") or s.get("lines_of_code")
    if not isinstance(loc, dict) or not isinstance(loc.get("code"), int):
        return None
    k = math.floor(loc["code"] / 1000 + 0.5)  # Math.round, not banker's rounding
    title = f"{loc['code']:,} code lines / {loc['total']:,} total / {loc['files']} files"
    if s.get("version"):
        title += f" (v{s['version']})"
    return loc, f"~{k}k", title


def specs(s: dict) -> dict:
    """{page: [(kind, key, value, title)]}. kind is "id", "class" or "pattern".

    Each value is computed the way the page's own script computes it, so the
    literal is what that script would write.
    """
    out: dict = {}
    got = _loc(s)
    surf = _get(s, "kpis", "surface") or {}
    size = _get(s, "kpis", "size") or {}
    caps = surf.get("capabilities") or {}
    subs = size.get("sub_packages") or {}
    svg = size.get("svg_templates")

    gs = []
    if got:
        loc, text, title = got
        gs += [
            ("id", "stat-loc", text, title),
            (
                "id",
                "stat-loc-detail",
                f"{loc['total']:,} total across {loc['files']} files. Built on numpy, "
                "pandas, scipy, scikit-learn, requests.",
                None,
            ),
            ("id", "panel-size-code", _num(loc["code"]), None),
            ("id", "panel-size-code-2", _num(loc["code"]), None),
            ("id", "panel-size-noncode", _num(loc["total"] - loc["code"]), None),
            ("id", "panel-size-total", _num(loc["total"]), None),
            ("id", "panel-size-files", _num(loc["files"]), None),
        ]
    gs += [
        ("id", "stat-subpackages", _raw(subs.get("count")), None),
        ("id", "panel-packages-count", _raw(subs.get("count")), None),
        (
            "id",
            "stat-subpackages-detail",
            None if svg is None else f"Plus {svg} SVG templates from the rendering package.",
            None,
        ),
        (
            "pattern",
            r"The rendering package produces (\d+) renderable SVG templates\.",
            _raw(svg),
            None,
        ),
        ("id", "stat-capabilities", _raw(caps.get("rows")), None),
        ("id", "capability-panel-count", _raw(caps.get("rows")), None),
        ("id", "capability-panel-rows", _raw(caps.get("rows")), None),
        ("id", "capability-panel-objects", _raw(caps.get("objects")), None),
        (
            "id",
            "stat-capabilities-detail",
            None
            if caps.get("objects") is None
            else f"Registry rows naming {caps['objects']} objects.",
            None,
        ),
        ("id", "note-cap-rows", _raw(caps.get("rows")), None),
        ("id", "note-cap-objects", _raw(caps.get("objects")), None),
        ("class", "stat-modules", _raw(surf.get("modules_scanned")), None),
        ("id", "note-total", _num(_get(surf, "total", "total")), None),
    ]
    for kind in ("functions", "classes", "methods"):
        total = _get(surf, kind, "total")
        for el in (f"stat-{kind}", f"panel-{kind}-count", f"open-{kind}"):
            gs.append(("id", el, _raw(total), None))
    out["getting-started/index.html"] = gs

    gate = _get(s, "kpis", "release_gate") or {}
    ci = _get(s, "kpis", "hardening", "ci") or {}
    cl = [
        ("id", "stat-version", s.get("version"), None),
        ("id", "stat-status", s.get("status"), None),
        ("id", "stat-gate-date", gate.get("measured_on"), None),
        ("id", "stat-gate-beta", gate.get("beta_verdict"), None),
        ("id", "stat-gate-full", gate.get("verdict"), None),
        ("id", "stat-cov", _raw(ci.get("coverage_pct")), None),
        ("id", "stat-cov-asof", ci.get("as_of"), None),
    ]
    if got:
        cl.append(("id", "stat-loc", got[1], got[2]))
    out["concepts/changelog.html"] = cl
    out["concepts/references.html"] = [("id", "stat-version", s.get("version"), None)]
    return out


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def apply(page: str, items: list) -> tuple[str, list]:
    """Rewrite each literal; return the new page and what could not be written."""
    skipped = []
    for kind, key, value, title in items:
        if value is None:
            skipped.append(f"{key}: not in library-stats.json, literal kept")
            continue
        if kind == "pattern":
            rx = re.compile(key)
            if not rx.search(page):
                skipped.append(f"{key}: pattern not on the page")
                continue
            page = rx.sub(lambda m: m.group(0).replace(m.group(1), value, 1), page)
            continue
        attr = f'id="{key}"' if kind == "id" else f'class="{key}"'
        rx = re.compile(r"(<(\w+)\b[^>]*\b" + re.escape(attr) + r"[^>]*>)([^<]*)(</\2>)")
        if not rx.search(page):
            skipped.append(f"{key}: no element on the page")
            continue

        def repl(m, value=value, title=title):
            open_tag = m.group(1)
            if title is not None:
                if 'title="' in open_tag:
                    open_tag = re.sub(r'title="[^"]*"', f'title="{_esc(title)}"', open_tag)
                else:
                    open_tag = open_tag[:-1] + f' title="{_esc(title)}">'
            return f"{open_tag}{_esc(value)}{m.group(4)}"

        page = rx.sub(repl, page, count=0 if kind == "class" else 1)
    return page, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if any literal is stale")
    args = ap.parse_args()
    if not STATS.exists():
        print(
            f"could not read {STATS.relative_to(ROOT)}: run scripts/refresh-manifest.sh",
            file=sys.stderr,
        )
        return 1
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    stale = []
    for rel, items in specs(stats).items():
        path = SITE / rel
        old = path.read_text(encoding="utf-8")
        new, skipped = apply(old, items)
        for line in skipped:
            print(f"  {rel}: {line}")
        if new != old:
            stale.append(rel)
            if not args.check:
                path.write_text(new, encoding="utf-8")
    if args.check and stale:
        print(
            "STALE fallback figures in: "
            + ", ".join(stale)
            + "; run scripts/stamp_page_fallbacks.py"
        )
        return 1
    print(
        ("rewrote " + ", ".join(stale))
        if stale
        else "every fallback figure matches library-stats.json"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
