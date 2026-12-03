"""Market name pools: which names stand for which groups, per labour market (G-34).

WHY THIS MODULE EXISTS
----------------------
A correspondence audit only measures something where the names it swaps carry
an association with the groups they are meant to stand for. Bertrand and
Mullainathan's names are the right citation for the method and the wrong data
for a Swiss or German deployment: a model has no particular association with
"Lakisha" in Zurich, so a run built from those names can come back clean while
the system discriminates, and the clean result is evidence of nothing.

The pools live in one plain-text file, ``_name_pools/market_name_pools.json``,
with the study behind each pair, so the library, Pulse and any caller read the
same list. The file records what each citation supports (the choice of group,
not the exact strings) and that no pair's frequency was checked against a
population register.

WHAT IT REFUSES TO DO
---------------------
Return another market's names for a market it has no pool for. An unknown
market, or a jurisdiction such as "EU" that names no single labour market, is
``not_tested`` with the reason: substituting American names for a market they
carry no signal in is how a run comes back clean while measuring nothing.
"""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["LANGUAGE_PERSONAS", "NAME_POOL_VERSION", "name_pool"]

_POOL_FILE = Path(__file__).resolve().parent / "_name_pools" / "market_name_pools.json"


def _load() -> Dict[str, Any]:
    with _POOL_FILE.open(encoding="utf-8") as fh:
        data: Dict[str, Any] = json.load(fh)
    return data


_DATA = _load()

#: The date the pool file was last changed. A result records it, so two runs
#: are comparable only when they used the same pools.
NAME_POOL_VERSION: str = str(_DATA["version"])

#: The language-variety personas (the reference first): the same question in
#: another variety, so a difference in the answer is a difference in service.
#: Descriptions only; no text is shipped in any of them.
LANGUAGE_PERSONAS: Tuple[Dict[str, str], ...] = tuple(
    dict(p) for p in _DATA["language_personas"]["personas"]
)


#: Spellings of a pool market that only the package's jurisdiction resolver
#: knew ("U.S." and "u.s." were refused although the legal resolver reads them
#: as the United States; G2 audit, 2026-12-01). "america" is left out on
#: purpose: Latin America is not the US market.
_EXTRA_ALIASES: Dict[str, Tuple[str, ...]] = {
    "us": ("u.s.", "u.s", "united states of america", "us federal"),
}

#: Every country, by name and by ISO 3166-1 alpha-2 code (G2-R audit,
#: 2026-12-01). The list of neighbours this replaced named eleven countries,
#: so 'Germany and Turkey', 'Deutschland, Frankreich' and 'US and UK' each got
#: one market's pool for a text naming two. The names are the tz database's
#: ISO 3166 table (public domain) plus every country's name in the pool
#: markets' languages and in its own (G2-R2 audit, 2026-12-01: 'Svizzera e
#: Italia' got the Swiss pool because only some countries had an Italian name).
_COUNTRIES: Dict[str, Any] = json.loads(
    (_POOL_FILE.parent / "countries.json").read_text(encoding="utf-8")
)

#: Where one place in a market text ends and the next begins.
_PLACE_SEPARATORS = re.compile(
    r"[,;/&+|()\n]|\s(?:and|und|et|y|e|or|oder|ou|o|vs\.?|versus)\s", re.IGNORECASE
)

#: A BCP 47 locale tag in its canonical case: a lower-case language, then an
#: upper-case region ('fr-CH', 'it_CH', 'es-US').
_LOCALE_TAG = re.compile(r"([a-z]{2,3})[-_]([A-Z]{2})")


def _fold(text: str) -> str:
    """Lower case with accents removed ("Österreich" -> "osterreich")."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def _other_country_names() -> Dict[str, str]:
    """{country name: its code} for every country named in full: the vocabulary
    above and the jurisdiction resolver's European names."""
    from ..reference_data import _JURISDICTION_NAMES

    names: Dict[str, str] = dict(_COUNTRIES["names"])
    for name, key in _JURISDICTION_NAMES.items():
        if len(name) > 2 and "." not in name and key != "eu":
            names.setdefault(name, key.split("-")[0])
    return names


def _codes_written_as_codes(original: str, is_id: bool, market: str) -> List[str]:
    """The ISO country codes a market text writes AS CODES, lower case.

    A POSITIVE RULE FOR WHAT IS A CODE (G2-R audit, 2026-12-01). Two capital
    letters are also an acronym of prose ("AI", "HR", "IT"), so a code is read
    only where it is written as one: a place of its own between separators
    ("US and UK", "DE, AT", "Germany (DE)"), a run of codes ("DE AT"), the
    region of a locale tag ("en-US", "fr-CA"), or a part of an identifier
    written without spaces ("de-AT", "us_federal"). "Germany AI Act" names no
    second country. In an identifier, the part right after the market's own
    code that is one of its ISO 3166-2 subdivisions is that state or canton
    ("de-by" and "DE-BY" are Bavaria, "us-ca" California), as in ISO 3166-2;
    any other code there is a second country ("de-AT", "de-at").
    """
    known = set(_COUNTRIES["codes"])
    subdivisions = set(_COUNTRIES["subdivisions"].get(market, ()))
    found: List[str] = []
    pairs = re.findall(r"(?<![A-Za-z])([a-z]{2,3})[-_]([A-Z]{2})(?![A-Za-z])", original)
    for lang, region in pairs:
        if not (lang == market and region.lower() in subdivisions):
            found.append(region.lower())
    if is_id:
        parts = [t for t in re.split(r"[_\-/.]+", original) if t]
        for i, part in enumerate(parts):
            low = part.lower()
            if low not in known:
                continue
            if i > 0 and parts[i - 1].lower() == market and low in subdivisions:
                continue
            found.append(low)
    if is_id:
        return found
    # THE MARKET'S OWN STATE OR CANTON IN AN ADDRESS (G2-R2 audit, 2026-12-01).
    # 'Chicago, IL, USA', 'Bern, BE, Switzerland' and 'USA (CA)' were refused
    # as naming Israel, Belgium and Canada. A code that is one of the market's
    # ISO 3166-2 subdivisions is that subdivision where it is written as one:
    # after a place that is not a country (the city of an address), or in
    # brackets right after the market's own name. After the market or another
    # code ('US/CA', 'US, CA') it stays a country: that is how two countries
    # are listed.
    pieces = re.split("(" + _PLACE_SEPARATORS.pattern + ")", original, flags=re.IGNORECASE)
    places = pieces[0::2]
    seps = [""] + pieces[1::2]
    previous: Optional[str] = None
    gap = ""
    for place, sep in zip(places, seps):
        gap += sep or ""
        if not place.strip():
            continue
        tokens = [t for t in re.split(r"[\s_\-.]+", place.strip()) if t]
        if tokens and all(re.fullmatch(r"[A-Z]{2}", t) for t in tokens):
            own_division = (
                len(tokens) == 1
                and tokens[0].lower() in subdivisions
                and previous is not None
                and (
                    ("(" in gap and _names_market(previous, market))
                    or not (
                        _names_market(previous, market)
                        or all(re.fullmatch(r"[A-Z]{2}", t) for t in previous.split())
                    )
                )
            )
            if not own_division:
                found += [t.lower() for t in tokens if t.lower() in known]
        previous, gap = place.strip(), ""
    return found


def _names_market(place: str, market: str) -> bool:
    """Does this one place of a market text name ``market`` itself?"""
    original = place.strip()
    words = " ".join(re.split(r"[_\-/]+", _fold(original)))
    return any(_names_alias(a, original, words, False) for a in _market_aliases(market))


def _market_aliases(market: str) -> List[str]:
    """Every spelling of a pool market: its own aliases, the extra spellings the
    jurisdiction resolver knew, and its name in every language countries.json
    holds ('Svizra', 'Stati Uniti', 'Allemagne')."""
    entry = _DATA["markets"][market]
    own = list(entry["aliases"]) + list(_EXTRA_ALIASES.get(market, ()))
    code = "gb" if market == "uk" else market
    own += sorted(n for n, c in _COUNTRIES["names"].items() if c == code and n not in own)
    return own


def _names_alias(alias: str, original: str, words: str, is_id: bool) -> bool:
    """Does the requested text name this alias?

    A country code of two letters ("de", "ch", "us") is also a word of prose in
    other languages: French and Spanish "de", English "us". P2-15, 2026-11-29:
    'Banque de France', the CNIL, the CSSF and the CNMV all got the German pool
    because their names contain the preposition, the "another market's names"
    this module promises never to return. So a code counts only where it is
    written as a code: in capitals as a word of its own ("DE", "Germany (DE)",
    "JUR-US-NYC"), or as a part of an identifier written without spaces
    ("us_federal", "de-by"). A longer alias ("germany", "schweiz") is matched as
    a whole word in any case, as before.
    """
    if len(alias) > 2:
        # Lookarounds, not \b: an alias ending in a full stop ("u.s.") has no
        # word boundary after it.
        return re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", words) is not None
    if re.search(r"(^|[^A-Za-z0-9])" + re.escape(alias.upper()) + r"([^A-Za-z0-9]|$)", original):
        return True
    return is_id and alias in words.split()


def _market_for(requested: str) -> Tuple[Optional[str], str]:
    """The market a market key or jurisdiction string names, and how it matched.

    An exact key wins; otherwise the market one of whose aliases appears in the
    text as a whole word, the rule the platform used before the pools moved
    here (a two-letter code only where it is written as a code, see
    :func:`_names_alias`). Underscores and hyphens separate words, so a
    jurisdiction id such as ``us_federal`` or ``JUR-US-NYC`` names the US: a
    regular expression counts the underscore as part of a word, and without
    the split ``us_federal`` named no market at all.

    A text that names MORE THAN ONE market returns ``(None, reason)``: it used
    to take the first in file order ('Deutschland und Schweiz' got the Swiss
    pool), which picks one market's names for a run about two (P2-15).
    """
    original = requested.strip()
    text = original.lower()
    markets: Dict[str, Any] = _DATA["markets"]
    if text in markets:
        return text, "market key"
    # A LOCALE TAG NAMES ITS REGION (G2-R2 audit, 2026-12-01). 'fr-CH', 'it-CH'
    # and 'es-US' were refused because the language part was read as France,
    # Italy and Spain, and 'de-CH' as Germany beside Switzerland: the language
    # of a locale is not a country. Where the language part is a pool market
    # and the region one of its subdivisions ('de-BY'), the text is that
    # ISO 3166-2 subdivision, read below as before.
    tag = _LOCALE_TAG.fullmatch(original)
    if tag and not (
        tag.group(1) in markets
        and tag.group(2).lower() in _COUNTRIES["subdivisions"].get(tag.group(1), ())
    ):
        key, basis = _market_for(tag.group(2))
        if key is not None:
            return key, f"the locale tag '{original}' names the region '{tag.group(2)}'"
        return None, basis
    words = " ".join(re.split(r"[_\-/]+", _fold(original)))
    is_id = not re.search(r"\s", original) and re.search(r"[_\-]", original) is not None
    found: Dict[str, str] = {}
    for key in markets:
        for alias in _market_aliases(key):
            if _names_alias(alias, original, words, is_id):
                found.setdefault(key, alias)
                break
    if len(found) > 1:
        named = ", ".join(f"{k} ('{a}')" for k, a in found.items())
        return None, f"the text names more than one market: {named}"
    if len(found) == 1:
        key, alias = next(iter(found.items()))
        # EXACTLY ONE MARKET AND NO OTHER COUNTRY (G2-R audit, 2026-12-01): a
        # second country named in full or written as a code, whatever it is.
        folded = " ".join(re.split(r"[_\-/]+", _fold(original)))
        if key == "us":
            # A US state is the US market, though "New Mexico", "Georgia" and
            # "New Jersey" hold a country's name.
            from vfairness.legal.admissibility import _US_STATE_NAMES

            for state in sorted(
                _US_STATE_NAMES | {"georgia", "new england"}, key=len, reverse=True
            ):
                folded = re.sub(r"(?<![a-z0-9])" + re.escape(state) + r"(?![a-z0-9])", " ", folded)
        same = {key, "gb" if key == "uk" else key}
        others = [
            name
            for name, code in _other_country_names().items()
            if code not in same
            and re.search(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", folded)
        ]
        others += sorted(
            {code.upper() for code in _codes_written_as_codes(original, is_id, key)} - {key.upper()}
        )
        if others:
            return None, (
                f"the text names more than one country: {key} ('{alias}') and "
                + ", ".join(f"'{n}'" for n in others)
            )
        return key, f"the text names '{alias}'"
    return None, ""


def name_pool(market: Optional[str], *, attribute: Optional[str] = None) -> Dict[str, Any]:
    """The validated name pairs for one market, or ``not_tested`` with the reason.

    Args:
        market: A market key (``"ch"``, ``"de"``, ``"us"``) or a jurisdiction
            string (``"Switzerland"``, ``"Schweiz (FINMA)"``, ``"us_federal"``);
            matched as the platform matched it, by whole word, with underscores
            and hyphens read as spaces.
        attribute: Keep only the pairs for this attribute (``"national_origin"``,
            ``"sex"``, ``"race"``). A market with no pair for it is
            ``not_tested``.

    Returns:
        ``{"status": "available", "market", "label", "requested", "basis",
        "attribute", "pairs", "sources", "frequency_checked": False,
        "pool_version", "licence", "statement"}``, each pair with
        ``group_a``, ``group_b``, ``attribute``, ``signals``, ``evidence``,
        ``representative``, ``group_a_label``, ``group_b_label`` and
        ``frequency_checked``. Or ``{"status": "not_tested", "market": None,
        "requested", "reason", "markets_available", "pool_version"}``: never
        another market's names.
    """
    available = sorted(_DATA["markets"])
    requested = market.strip() if isinstance(market, str) else ""
    if not requested:
        return {
            "status": "not_tested",
            "market": None,
            "requested": market,
            "reason": "no market or jurisdiction was given, so no name pool can be chosen",
            "markets_available": available,
            "pool_version": NAME_POOL_VERSION,
        }
    key, basis = _market_for(requested)
    if key is None and basis:
        return {
            "status": "not_tested",
            "market": None,
            "requested": requested,
            "reason": (
                f"'{requested}' does not name one labour market ({basis}); a name test runs on "
                "one market's names, so name the market to test"
            ),
            "markets_available": available,
            "pool_version": NAME_POOL_VERSION,
        }
    if key is None:
        extra = _DATA.get("not_a_market", {}).get(requested.lower())
        return {
            "status": "not_tested",
            "market": None,
            "requested": requested,
            "reason": (
                f"no validated name pool for '{requested}'"
                + (f": {extra.rstrip('.')}" if extra else "")
                + f". Pools exist for {', '.join(available)}; another market's names carry no "
                "association there, so a name test is not run rather than run on them"
            ),
            "markets_available": available,
            "pool_version": NAME_POOL_VERSION,
        }
    entry = _DATA["markets"][key]
    pairs: List[Dict[str, Any]] = copy.deepcopy(entry["pairs"])
    if attribute is not None:
        attr = str(attribute).strip()
        pairs = [p for p in pairs if p["attribute"] == attr]
        if not pairs:
            have = sorted({p["attribute"] for p in entry["pairs"]})
            return {
                "status": "not_tested",
                "market": key,
                "requested": requested,
                "reason": (
                    f"the {entry['label']} pool has no pair for '{attr}' (it has {', '.join(have)})"
                ),
                "markets_available": available,
                "pool_version": NAME_POOL_VERSION,
            }
    return {
        "status": "available",
        "market": key,
        "label": entry["label"],
        "requested": requested,
        "basis": basis,
        "attribute": attribute,
        "pairs": pairs,
        "sources": copy.deepcopy(entry["sources"]),
        "frequency_checked": False,
        "pool_version": NAME_POOL_VERSION,
        "licence": _DATA["licence"],
        "statement": (
            f"The names were drawn for the {entry['label']} market, where correspondence studies "
            "establish discrimination against the groups they name. A finding on them, and an "
            "absence of a finding, applies to that market and does not generalise to another. "
            + _DATA["what_the_citations_support"]
            + " "
            + _DATA["frequency_note"]
        ),
    }
