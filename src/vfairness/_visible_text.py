"""Does a string carry text a reader can see? One positive rule for the package.

``str.strip()`` removes whitespace as Python defines it, which does not include
the Unicode format characters: a string of the zero-width space, the zero-width
joiner, the word joiner or the byte order mark survives it, truthy and invisible
(G2-R2 audit, 2026-12-01: such a string was scored as a retrieved passage and
kept as a face label). A list of invisible characters is the list that fails
next, so the rule is stated positively instead: a string carries text when it
holds at least one letter, number, punctuation mark or symbol (Unicode general
categories L, N, P and S). Separators, controls, format characters, private use,
unassigned codepoints and combining marks with no base put no readable mark on
the page. The codepoints are named in prose, never pasted, because a reader
cannot tell one invisible character from another by eye.
"""

from __future__ import annotations

import unicodedata
from typing import Any

__all__ = ["has_visible_text"]

#: The major Unicode general categories that put a readable mark on the page.
_VISIBLE_MAJOR_CATEGORIES = frozenset("LNPS")


def has_visible_text(value: Any) -> bool:
    """True when ``value`` is a string holding a letter, number, punctuation or symbol."""
    return isinstance(value, str) and any(
        unicodedata.category(ch)[0] in _VISIBLE_MAJOR_CATEGORIES for ch in value
    )
