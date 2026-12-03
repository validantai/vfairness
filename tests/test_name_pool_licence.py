"""The CLDR country names ship with their licence notice.

src/vfairness/llm/_name_pools/countries.json holds country names taken from the
Unicode CLDR locale data (G2-R2 fix B2, 2026-12-01). The Unicode License v3 lets
them be copied only if its copyright and permission notice appears with all
copies, so the notice sits beside the data, NOTICE names both, and the data file
points at the notice.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "src" / "vfairness" / "llm" / "_name_pools"


def test_the_unicode_licence_notice_is_beside_the_names():
    text = (FOLDER / "Unicode-License-v3.txt").read_text(encoding="utf-8")
    assert "UNICODE LICENSE V3" in text
    assert "COPYRIGHT AND PERMISSION NOTICE" in text
    assert "Unicode, Inc." in text
    assert "this copyright and permission notice appear with all copies" in text
    assert "SPDX-License-Identifier: Unicode-3.0" in text


def test_the_names_and_notice_point_at_each_other():
    source = json.loads((FOLDER / "countries.json").read_text(encoding="utf-8"))["_source"]
    assert "CLDR" in source and "Unicode-License-v3.txt" in source
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "src/vfairness/llm/_name_pools/countries.json" in notice
    assert "src/vfairness/llm/_name_pools/Unicode-License-v3.txt" in notice
