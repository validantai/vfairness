"""The fallback figures in the docs pages must be the ones library-stats.json holds.

The Getting Started tiles, the changelog stat box and the citation block fill
their figures from docs/site/data/library-stats.json in the browser and keep a
literal for everyone else, including the site search, which indexes the HTML. The
literals were typed once and read the September surface (475 functions, 1,558
units, ~141k lines) on 2026-11-30, while the file said 633, 1,781 and ~229k.
scripts/stamp_page_fallbacks.py writes them from the file; these tests hold the
pages to it and prove the stamper moves when the data moves.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "stamp_page_fallbacks.py"


def _mod():
    spec = importlib.util.spec_from_file_location("_stamp_page_fallbacks", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stats(functions: int, code: int, total: int, version: str = "0.3.0") -> dict:
    return {
        "version": version,
        "status": "Beta",
        "lines_of_code": {"code": code, "total": total, "files": 301},
        "kpis": {
            "size": {
                "lines_of_code": {"code": code, "total": total, "files": 301},
                "svg_templates": 45,
                "sub_packages": {"count": 18, "names": []},
            },
            "surface": {
                "functions": {"total": functions},
                "classes": {"total": 420},
                "methods": {"total": 740},
                "total": {"total": functions + 1160},
                "capabilities": {"rows": 216, "objects": 224},
                "modules_scanned": 260,
            },
            "release_gate": {
                "measured_on": "2027-01-05",
                "beta_verdict": "BETA READY",
                "verdict": "NOT READY",
            },
            "hardening": {"ci": {"coverage_pct": 93, "as_of": "2027-01-04"}},
        },
    }


_GS = (
    '<div id="stat-loc" title="old">~1k</div><div id="stat-loc-detail">old</div>'
    '<span id="stat-functions">475</span><span id="open-functions">475</span>'
    '<span class="stat-modules">204</span> and <span class="stat-modules">204</span>'
    '<span id="note-total">1,558</span><span id="stat-capabilities-detail">x</span>'
    "<p>The rendering package produces 44 renderable SVG templates.</p>"
)


def test_the_literals_move_with_the_stats():
    m = _mod()
    items = m.specs(_stats(633, 228_500, 297_320))["getting-started/index.html"]
    page, skipped = m.apply(_GS, items)
    # Each figure comes from its own key, formatted as the page script formats it.
    assert '<span id="stat-functions">633</span>' in page
    assert '<span id="open-functions">633</span>' in page
    assert page.count('<span class="stat-modules">260</span>') == 2
    assert '<span id="note-total">1,793</span>' in page
    assert "Registry rows naming 224 objects." in page
    assert "produces 45 renderable SVG templates" in page
    # Math.round, not banker's rounding: 228.5k reads ~229k.
    assert ">~229k</div>" in page
    assert 'title="228,500 code lines / 297,320 total / 301 files (v0.3.0)"' in page
    assert "297,320 total across 301 files." in page
    # A different surface gives different literals, so nothing is a constant.
    other, _ = m.apply(_GS, m.specs(_stats(700, 140_499, 200_000))["getting-started/index.html"])
    assert '<span id="stat-functions">700</span>' in other and ">~140k</div>" in other
    # Elements the snippet does not carry are reported, never invented.
    assert any("panel-size-code" in s for s in skipped)


def test_the_changelog_box_reads_the_gate_and_coverage():
    m = _mod()
    page = (
        '<strong id="stat-gate-beta">NOT BETA READY</strong><span id="stat-gate-date">x</span>'
        '<span id="stat-cov">81</span><span id="stat-cov-asof">2026-09-11</span>'
    )
    out, _ = m.apply(page, m.specs(_stats(633, 1000, 2000))["concepts/changelog.html"])
    assert '<strong id="stat-gate-beta">BETA READY</strong>' in out
    assert '<span id="stat-gate-date">2027-01-05</span>' in out
    assert '<span id="stat-cov">93</span>' in out and ">2027-01-04<" in out


def test_a_figure_the_stats_do_not_carry_keeps_its_literal():
    m = _mod()
    stats = _stats(633, 1000, 2000)
    del stats["kpis"]["surface"]["functions"]
    page, skipped = m.apply(_GS, m.specs(stats)["getting-started/index.html"])
    assert '<span id="stat-functions">475</span>' in page
    assert any(s.startswith("stat-functions: not in library-stats.json") for s in skipped)


@pytest.mark.generated_file
def test_the_published_pages_are_current():
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, cwd=ROOT
    )
    assert r.returncode == 0, r.stdout + r.stderr
