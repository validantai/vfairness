"""Cited, jurisdiction-keyed reference data: population shares and deprivation indices.

A representation check compares the groups in a dataset with the population the
system serves. That comparison is only as good as the population figures, so this
package ships them with their provenance: every table names its publisher, table
identifier, period, geography, licence, attribution text, the changes made to it
and the date it was read. Nothing here is typed by hand; every number is written
by ``scripts/build_reference_data.py`` from the publisher's own files, which is
also how the tables are refreshed.

What is packaged (G-43, G-44):

* population counts by sex, age band, citizenship and country of birth for the
  EU, its member states and the EFTA countries (Eurostat ``demo_pjan``,
  ``migr_pop1ctz``, ``migr_pop3ctb``, 1 January of the latest year);
* Switzerland and its cantons by sex, age band and citizenship (FSO STATPOP,
  STAT-TAB ``px-x-0102010000_101``, 31 December of the latest year);
* England and Wales, its two countries and the English regions by sex, age band
  and ethnic group (ONS Census 2021, TS008, TS007, TS021);
* area deprivation deciles for England (IoD 2025), Wales (WIMD 2025), Scotland
  (SIMD 2020v2) and Germany (GISD, by municipality, district and postcode).

Only sources whose terms allow commercial reuse with attribution are packaged.
Grounds a jurisdiction does not measure return an explicit "no reference data
here" answer with the reason (ethnicity is a census variable in the UK only among
the packaged jurisdictions; no packaged table covers the United States, because
its census API now requires a key and the library's old US table carries no
citation).
"""

from __future__ import annotations

import copy
import csv
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .._names import PROTECTED_ATTR_SYNONYMS, name_token_list, tokens_contain

__all__ = [
    "REFERENCE_GROUNDS",
    "reference_shares",
    "reference_catalogue",
    "deprivation_index",
]

_DATA = Path(__file__).resolve().parent / "data"

#: The grounds for which population shares can exist in this package.
REFERENCE_GROUNDS: Tuple[str, ...] = ("sex", "age", "citizenship", "country_of_birth", "ethnicity")

# ── jurisdictions ────────────────────────────────────────────────────────────

_EU27 = ("at be bg cy cz de dk ee el es fi fr hr hu ie it lt lu lv mt nl pl pt ro se si sk").split()
_EFTA = ["ch", "is", "li", "no"]

_JURISDICTION_NAMES: Dict[str, str] = {
    "eu": "eu",
    "eu27": "eu",
    "european union": "eu",
    "austria": "at",
    "osterreich": "at",
    "belgium": "be",
    "bulgaria": "bg",
    "cyprus": "cy",
    "czechia": "cz",
    "czech republic": "cz",
    "germany": "de",
    "deutschland": "de",
    "denmark": "dk",
    "estonia": "ee",
    "greece": "el",
    "gr": "el",
    "spain": "es",
    "finland": "fi",
    "france": "fr",
    "croatia": "hr",
    "hungary": "hu",
    "ireland": "ie",
    "italy": "it",
    "lithuania": "lt",
    "luxembourg": "lu",
    "latvia": "lv",
    "malta": "mt",
    "netherlands": "nl",
    "poland": "pl",
    "portugal": "pt",
    "romania": "ro",
    "sweden": "se",
    "slovenia": "si",
    "slovakia": "sk",
    "switzerland": "ch",
    "schweiz": "ch",
    "suisse": "ch",
    "svizzera": "ch",
    "iceland": "is",
    "liechtenstein": "li",
    "norway": "no",
    "uk": "uk",
    "gb": "uk",
    "united kingdom": "uk",
    "great britain": "uk",
    "britain": "uk",
    "england and wales": "uk-ew",
    "england": "uk-eng",
    "wales": "uk-wls",
    "scotland": "uk-sct",
    "northern ireland": "uk-nir",
    "us": "us",
    "usa": "us",
    "us-federal": "us",
    "united states": "us",
    "united states of america": "us",
    "america": "us",
    # The spellings legal.precedents read through a substring fallback until
    # P2-23 removed it; named here so they still resolve exactly.
    "u.s.": "us",
    "u.s": "us",
    "u s": "us",
    "us federal": "us",
}

_NO_DATA_REASONS: Dict[str, str] = {
    "us": (
        "no packaged table covers the United States: the Census Bureau's data API now requires a "
        "key, so no figure could be fetched and cited, and the library's old US table "
        "(use_default_benchmarks=True) is approximate and carries no table citation. Pass "
        "benchmarks= with figures from a cited US source."
    ),
    "uk-sct": (
        "Scotland's census is run by National Records of Scotland and is not packaged; the ONS "
        "Census 2021 tables cover England and Wales only."
    ),
    "uk-nir": (
        "Northern Ireland's census is run by NISRA and is not packaged; the ONS Census 2021 tables "
        "cover England and Wales only."
    ),
}


def _norm(text: Any) -> str:
    return " ".join(name_token_list(text)).replace("_", " ")


def _resolve_jurisdiction(jurisdiction: Any) -> Tuple[Optional[str], Optional[str]]:
    """``(key, reason)``: a jurisdiction key this package knows, or None with why.

    A list resolves only when every item resolves to the same key: which law and
    which population apply is the caller's decision, not a tiebreak's.
    """
    if jurisdiction is None:
        return None, "no jurisdiction was given"
    items = list(jurisdiction) if isinstance(jurisdiction, (list, tuple, set)) else [jurisdiction]
    keys = []
    for item in items:
        raw = str(item or "").strip().lower()
        if not raw:
            continue
        key = None
        if raw in _EU27 or raw in _EFTA:
            key = raw
        elif raw in _JURISDICTION_NAMES:
            key = _JURISDICTION_NAMES[raw]
        else:
            norm = _norm(raw)
            key = _JURISDICTION_NAMES.get(norm)
            if key is None and norm in _EU27 + _EFTA:
                key = norm
        if key is None:
            return None, f"the jurisdiction {item!r} is not one this package has reference data for"
        keys.append(key)
    if not keys:
        return None, "no jurisdiction was given"
    if len(set(keys)) > 1:
        return None, (
            f"the jurisdictions {items!r} resolve to different populations ({sorted(set(keys))}); "
            "pass the one whose population the data should represent"
        )
    return keys[0], None


# ── grounds ──────────────────────────────────────────────────────────────────

_GROUND_WORDS: Dict[str, str] = {
    "sex": "sex",
    "gender": "sex",
    "age": "age",
    "age_group": "age",
    "age_band": "age",
    "age_bracket": "age",
    "citizenship": "citizenship",
    "nationality": "citizenship",
    "staatsangehorigkeit": "citizenship",
    "staatsangehoerigkeit": "citizenship",
    "nationalitat": "citizenship",
    "nationalite": "citizenship",
    "nacionalidad": "citizenship",
    "nazionalita": "citizenship",
    "country_of_birth": "country_of_birth",
    "birth_country": "country_of_birth",
    "place_of_birth": "country_of_birth",
    "birthplace": "country_of_birth",
    "geburtsland": "country_of_birth",
    "ethnicity": "ethnicity",
    "ethnic_group": "ethnicity",
    "ethnic": "ethnicity",
    "ethnic_origin": "ethnicity",
    "race": "ethnicity",
    "race_ethnicity": "ethnicity",
}
_SYNONYM_CLASS_TO_GROUND = {"gender": "sex", "age": "age", "race": "ethnicity"}


def _resolve_ground(attribute: Any) -> Tuple[Optional[str], str]:
    """``(ground, basis)`` for a ground name or a column name, whole-token."""
    tokens = name_token_list(attribute)
    if not tokens:
        return None, "the name is empty"
    joined = "_".join(tokens)
    if joined in REFERENCE_GROUNDS:
        return joined, "named"
    if joined in _GROUND_WORDS:
        return _GROUND_WORDS[joined], f"{joined!r} is a name for this ground"
    cls = PROTECTED_ATTR_SYNONYMS.get(joined)
    if cls in _SYNONYM_CLASS_TO_GROUND:
        return _SYNONYM_CLASS_TO_GROUND[cls], f"{joined!r} is a synonym of {cls!r}"
    if cls == "national_origin" or joined == "national_origin":
        return None, (
            f"{joined!r} could mean citizenship or country of birth, which are different "
            "measures; pass ground='citizenship' or ground='country_of_birth'"
        )
    hits = []
    for word in sorted(_GROUND_WORDS, key=lambda w: -len(name_token_list(w))):
        if tokens_contain(tokens, word) and _GROUND_WORDS[word] not in hits:
            hits.append(_GROUND_WORDS[word])
    for syn, cls in PROTECTED_ATTR_SYNONYMS.items():
        g = _SYNONYM_CLASS_TO_GROUND.get(cls)
        if g and tokens_contain(tokens, syn) and g not in hits:
            hits.append(g)
    if len(hits) == 1:
        return hits[0], f"{joined!r} contains a name of this ground"
    if len(hits) > 1:
        return None, f"{joined!r} names more than one ground ({', '.join(hits)})"
    return None, f"{joined!r} names no ground with reference data ({', '.join(REFERENCE_GROUNDS)})"


# Spellings a dataset may use, folded onto the packaged categories. A spelling is
# never a category of its own and carries no share.
_ALIASES: Dict[str, Dict[str, str]] = {
    "sex": {
        **{
            k: "male"
            for k in (
                "m",
                "man",
                "men",
                "males",
                "mann",
                "maennlich",
                "männlich",
                "homme",
                "masculin",
                "uomo",
                "maschio",
                "hombre",
                "masculino",
            )
        },
        **{
            k: "female"
            for k in (
                "f",
                "w",
                "woman",
                "women",
                "females",
                "frau",
                "weiblich",
                "femme",
                "féminin",
                "feminin",
                "donna",
                "femmina",
                "mujer",
                "femenino",
            )
        },
    },
    "age": {
        "<18": "under_18",
        "0-17": "under_18",
        "minor": "under_18",
        "65_plus": "65+",
        ">=65": "65+",
        "65 and over": "65+",
    },
    "citizenship": {
        "national": "nationals",
        "citizen": "nationals",
        "domestic": "nationals",
        "foreign": "foreign_citizens",
        "foreigner": "foreign_citizens",
        "foreigners": "foreign_citizens",
        "non_national": "foreign_citizens",
        "non-national": "foreign_citizens",
    },
    "country_of_birth": {
        "native": "born_in_reporting_country",
        "native_born": "born_in_reporting_country",
        "foreign_born": "born_abroad",
        "born abroad": "born_abroad",
    },
    "ethnicity": {
        "asian": "asian, asian british or asian welsh",
        "black": "black, black british, black welsh, caribbean or african",
        "mixed": "mixed or multiple ethnic groups",
        "white": "white",
        "other": "other ethnic group",
    },
}

# Derived schemes: the published categories summed into coarser ones. Each is a
# change to the data and is stated as such on every result that uses it.
_SCHEMES: Dict[str, Dict[str, Any]] = {
    "citizenship:binary": {
        "ground": "citizenship",
        "map": {
            "nationals": "nationals",
            "citizens_of_other_eu27_countries": "foreign_citizens",
            "citizens_of_non_eu27_countries": "foreign_citizens",
            "stateless": "foreign_citizens",
            "foreign_citizens": "foreign_citizens",
            "unknown": "unknown",
        },
        "statement": "citizens of other EU27 countries, of non-EU27 countries and stateless persons summed into foreign_citizens",
    },
    "country_of_birth:binary": {
        "ground": "country_of_birth",
        "map": {
            "born_in_reporting_country": "born_in_reporting_country",
            "born_in_other_eu27_country": "born_abroad",
            "born_outside_eu27": "born_abroad",
            "unknown": "unknown",
        },
        "statement": "births in other EU27 countries and outside the EU27 summed into born_abroad",
    },
    "ethnicity:high_level": {
        "ground": "ethnicity",
        "prefix": True,
        "statement": "the 19 ONS ethnic groups summed into the five high-level groups named before the colon",
    },
}


@lru_cache(maxsize=1)
def _population() -> Dict[str, Any]:
    with open(_DATA / "population.json", encoding="utf-8") as fh:
        doc: Dict[str, Any] = json.load(fh)
    return doc


@lru_cache(maxsize=1)
def _deprivation_records() -> Dict[str, Any]:
    with open(_DATA / "deprivation.json", encoding="utf-8") as fh:
        doc: Dict[str, Any] = json.load(fh)
    return doc


def _source_family(source_id: str) -> str:
    return source_id.split("_", 1)[0]


def _tables_for(ground: str, geo_codes: Sequence[str]) -> List[Dict[str, Any]]:
    want = {c.upper() for c in geo_codes}
    return [
        t
        for t in _population()["tables"]
        if t["ground"] == ground and str(t["geography"]["code"]).upper() in want
    ]


def _default_geographies(key: str) -> List[str]:
    """The geography codes that stand for a whole jurisdiction, best first."""
    if key == "eu":
        return ["EU27_2020"]
    if key == "uk":
        return ["K04000001"]
    if key == "uk-ew":
        return ["K04000001"]
    if key == "uk-eng":
        return ["E92000001"]
    if key == "uk-wls":
        return ["W92000004"]
    return [key.upper()]


# The ONS (GSS) geography codes each UK key covers: a nation letter and eight
# digits (E England, W Wales, S Scotland, N Northern Ireland) or a K code for a
# combination (K02 United Kingdom, K03 Great Britain, K04 England and Wales).
# P2-09 (2026-11-29): this used to be `code.startswith(("K04", "E", "W"))` for
# every UK key, which also admits the Eurostat tables EE (Estonia), EL (Greece),
# ES (Spain) and EU27_2020, and gave Scotland, England and Wales each other's
# tables. Measured: reference_shares("sex", "uk", geography="Spain") answered
# "available" with Spain's figures as the UK reference.
_UK_GEOGRAPHY_CODES: Dict[str, re.Pattern[str]] = {
    "uk": re.compile(r"(?:K0[234]\d{6}|[ENSW]\d{8})"),
    "uk-ew": re.compile(r"(?:K04\d{6}|[EW]\d{8})"),
    "uk-eng": re.compile(r"E\d{8}"),
    "uk-wls": re.compile(r"W\d{8}"),
    "uk-sct": re.compile(r"S\d{8}"),
    "uk-nir": re.compile(r"N\d{8}"),
}

# The nations whose deprivation indices a UK key covers (None: every UK index).
_UK_NATIONS: Dict[str, Optional[Tuple[str, ...]]] = {
    "uk": None,
    "uk-ew": ("england", "wales"),
    "uk-eng": ("england",),
    "uk-wls": ("wales",),
    "uk-sct": ("scotland",),
    "uk-nir": ("northern ireland",),
}


def _in_jurisdiction(key: str, code: Any) -> bool:
    """Whether a table's geography code lies inside jurisdiction ``key``."""
    code = str(code).upper()
    pattern = _UK_GEOGRAPHY_CODES.get(key)
    if pattern is not None:
        return pattern.fullmatch(code) is not None
    if key == "ch":
        return code == "CH" or code.startswith("CH-")
    return code == _default_geographies(key)[0].upper()


def _match_geography(key: str, geography: Any) -> Tuple[List[str], Optional[str]]:
    """Codes of the tables whose geography matches ``geography`` inside ``key``."""
    if geography is None or str(geography).strip() == "":
        return _default_geographies(key), None
    want = str(geography).strip()
    upper = want.upper()
    tables = _population()["tables"]
    in_juris = [t for t in tables if _in_jurisdiction(key, t["geography"]["code"])]
    codes = sorted(
        {
            str(t["geography"]["code"])
            for t in in_juris
            if str(t["geography"]["code"]).upper() in (upper, f"CH-{upper}")
            or _norm(t["geography"]["name"]) == _norm(want)
        }
    )
    if not codes:
        names = sorted({f"{t['geography']['code']} ({t['geography']['name']})" for t in in_juris})
        return [], (
            f"no packaged geography {want!r} inside this jurisdiction; available: "
            + (", ".join(names[:40]) or "none")
        )
    return codes, None


def _apply_scheme(
    counts: Dict[str, int], scheme: Optional[str], ground: str
) -> Tuple[Dict[str, int], Optional[str]]:
    if not scheme:
        return dict(counts), None
    key = f"{ground}:{scheme}"
    spec = _SCHEMES.get(key)
    if spec is None:
        known = sorted(k.split(":", 1)[1] for k in _SCHEMES if k.startswith(f"{ground}:"))
        raise ValueError(f"no scheme {scheme!r} for {ground!r}; known: {known or 'none'}")
    out: Dict[str, int] = {}
    for cat, n in counts.items():
        if spec.get("prefix"):
            target = cat.split(":", 1)[0].strip()
        else:
            if cat not in spec["map"]:
                raise ValueError(f"category {cat!r} has no place in scheme {scheme!r}")
            target = spec["map"][cat]
        out[target] = out.get(target, 0) + int(n)
    return out, str(spec["statement"])


def _not_available(
    status: str, ground: Any, jurisdiction: Any, reason: str, **extra: Any
) -> Dict[str, Any]:
    out = {
        "status": status,
        "ground": ground,
        "jurisdiction": jurisdiction,
        "shares": None,
        "counts": None,
        "reason": reason,
        "statement": (
            "No reference shares are returned. This is a could-not-check for the representation "
            "of this ground here, not a finding that the data is representative."
        ),
    }
    out.update(extra)
    return out


def reference_shares(
    ground: str,
    jurisdiction: Any,
    geography: Optional[str] = None,
    *,
    period: Optional[str] = None,
    source: Optional[str] = None,
    scheme: Optional[str] = None,
    categories: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Population shares for one ground in one jurisdiction, with their citation.

    Args:
        ground: ``sex``, ``age``, ``citizenship``, ``country_of_birth`` or
            ``ethnicity``, or a column name that names one of them whole-token
            (``applicant_gender`` -> ``sex``, ``Geschlecht`` -> ``sex``). A name
            that could mean citizenship or country of birth (``national_origin``)
            is refused rather than guessed.
        jurisdiction: a country (ISO code or name: ``ch``, ``Germany``, ``uk``),
            ``eu``, or a list that resolves to one of them.
        geography: a packaged sub-national unit (a Swiss canton such as ``ZH``,
            an English region by code or name, ``england``); default the whole
            jurisdiction.
        period: the reference year wanted. A period the package does not hold is
            refused with the periods it does hold; another year is never
            substituted.
        source: ``eurostat``, ``fso`` or ``ons`` when more than one publisher
            covers the jurisdiction (Switzerland: the FSO by default).
        scheme: a coarser grouping of the published categories (``binary`` for
            citizenship and country of birth, ``high_level`` for ethnicity).
        categories: keep only these categories and rescale the shares over them
            (for example the adult age bands for an adult population); the
            rescaling is stated on the result.

    Returns:
        ``status`` ``"available"`` with ``shares`` (summing to 1), ``counts``,
        ``total``, ``geography``, ``period``, ``universe``, ``aliases`` (dataset
        spellings that fold onto the categories), ``table_id``, ``source`` (the
        full source record with licence and attribution), ``citation`` and
        ``changes``; or ``status`` ``"no_reference_data"`` (this jurisdiction has
        no packaged table for this ground), ``"not_found"`` (the geography or
        period asked for is not packaged) or ``"could_not_resolve"`` (the ground
        or jurisdiction is not understood), each with ``shares`` None and the
        reason.
    """
    g, g_basis = _resolve_ground(ground)
    if g is None:
        return _not_available("could_not_resolve", ground, jurisdiction, g_basis)
    key, j_reason = _resolve_jurisdiction(jurisdiction)
    if key is None:
        return _not_available(
            "could_not_resolve", g, jurisdiction, str(j_reason), ground_basis=g_basis
        )
    if key in _NO_DATA_REASONS:
        return _not_available(
            "no_reference_data", g, key, _NO_DATA_REASONS[key], ground_basis=g_basis
        )
    codes, geo_reason = _match_geography(key, geography)
    if not codes:
        return _not_available("not_found", g, key, str(geo_reason), ground_basis=g_basis)
    candidates = _tables_for(g, codes)
    if not candidates:
        if g == "ethnicity":
            reason = (
                f"no packaged table measures ethnicity for {key!r}: among the packaged sources only the "
                "ONS Census for England and Wales asks for ethnic group; Switzerland and the EU "
                "countries publish citizenship and country of birth instead"
            )
        else:
            reason = f"no packaged table covers {g!r} for {key!r}"
        return _not_available("no_reference_data", g, key, reason, ground_basis=g_basis)
    if source:
        family = str(source).strip().lower()
        chosen = [t for t in candidates if _source_family(t["source"]) == family]
        if not chosen:
            have = sorted({_source_family(t["source"]) for t in candidates})
            return _not_available(
                "not_found",
                g,
                key,
                f"source {source!r} has no table here; available: {have}",
                ground_basis=g_basis,
            )
        candidates = chosen
    else:
        # The national statistical office first, where one is packaged.
        order = {"fso": 0, "ons": 0, "eurostat": 1}
        best = min(order.get(_source_family(t["source"]), 2) for t in candidates)
        candidates = [t for t in candidates if order.get(_source_family(t["source"]), 2) == best]
    periods = sorted({t["period"] for t in candidates})
    if period is not None:
        chosen = [t for t in candidates if t["period"] == str(period)]
        if not chosen:
            return _not_available(
                "not_found",
                g,
                key,
                f"no packaged table for period {period!r}; packaged periods: {periods}. Another year "
                "is not substituted.",
                ground_basis=g_basis,
                periods_available=periods,
            )
        candidates = chosen
    else:
        candidates = [t for t in candidates if t["period"] == periods[-1]]
    candidates.sort(
        key=lambda t: (
            codes.index(str(t["geography"]["code"])) if str(t["geography"]["code"]) in codes else 99
        )
    )
    table = candidates[0]
    src = _population()["sources"][table["source"]]
    counts, scheme_statement = _apply_scheme(table["counts"], scheme, g)
    changes = [src["changes"]]
    if scheme_statement:
        changes.append(f"Grouped by this library: {scheme_statement}.")
    if categories is not None:
        keep = [str(c) for c in categories]
        unknown = [c for c in keep if c not in counts]
        if unknown:
            raise ValueError(f"categories {unknown} are not in this table; it has {sorted(counts)}")
        counts = {c: counts[c] for c in keep}
        changes.append(
            f"Restricted by this library to {keep} and rescaled over them; the shares describe that "
            "part of the population only."
        )
    total = sum(counts.values())
    if total <= 0:
        return _not_available(
            "no_reference_data",
            g,
            key,
            "the selected categories hold no people",
            ground_basis=g_basis,
        )
    shares = {c: n / total for c, n in counts.items()}
    by_folded = {c.lower(): c for c in shares}
    aliases = {
        a: by_folded[t.lower()] for a, t in _ALIASES.get(g, {}).items() if t.lower() in by_folded
    }
    return {
        "status": "available",
        "ground": g,
        "ground_basis": g_basis,
        "jurisdiction": key,
        "geography": dict(table["geography"]),
        "period": table["period"],
        "reference_date": src.get("reference_date"),
        "universe": src.get("universe") or "resident population",
        "shares": shares,
        "counts": counts,
        "total": total,
        "published_total": table["total"],
        "aliases": aliases,
        "scheme": scheme,
        "flags": list(table.get("flags", [])),
        "table_id": table["id"],
        "source_id": table["source"],
        # A deep copy: the record is the lru-cached one, and dict(src) shared its
        # nested licence, so editing one result's licence changed every later one.
        "source": copy.deepcopy(src),
        "citation": src["attribution"],
        "licence": src["licence"]["name"],
        "changes": " ".join(changes),
        "periods_available": periods,
        "reason": None,
    }


def reference_catalogue(ground: Optional[str] = None, jurisdiction: Any = None) -> Dict[str, Any]:
    """What reference data is packaged: tables, deprivation indices and sources.

    ``ground`` and ``jurisdiction`` narrow the listing. Each table row gives its
    id, ground, geography, period and source id; ``sources`` holds every source
    record (publisher, table id, URL, licence as read, attribution, changes,
    retrieval date, how it is refreshed). ``not_covered`` lists the
    jurisdiction-ground pairs that are known to have no packaged table and why.
    """
    pop = _population()
    g = None
    if ground is not None:
        g, basis = _resolve_ground(ground)
        if g is None:
            raise ValueError(basis)
    key = None
    if jurisdiction is not None:
        key, reason = _resolve_jurisdiction(jurisdiction)
        if key is None:
            raise ValueError(reason)
    rows = []
    for t in pop["tables"]:
        if g and t["ground"] != g:
            continue
        if key and not _in_jurisdiction(key, t["geography"]["code"]):
            continue
        rows.append(
            {
                "id": t["id"],
                "ground": t["ground"],
                "geography": t["geography"],
                "period": t["period"],
                "source": t["source"],
            }
        )
    dep = _deprivation_records()["indices"]
    indices = [
        {
            "id": k,
            "name": v["name"],
            "jurisdiction": v["jurisdiction"],
            "nation": v["nation"],
            "area_unit": v["area_unit"],
            "period": v["period"],
            "n_areas": v["n_areas"],
        }
        for k, v in sorted(dep.items())
        if key is None
        or v["jurisdiction"] == key
        or (
            key in _UK_NATIONS
            and v["jurisdiction"] == "uk"
            and (_UK_NATIONS[key] is None or v["nation"] in (_UK_NATIONS[key] or ()))
        )
    ]
    # Deep-copied so a caller editing a listed source or geography cannot
    # change the cached records every later call reads.
    return copy.deepcopy(
        {
            "retrieved": pop["retrieved"],
            "grounds": list(REFERENCE_GROUNDS),
            "tables": rows,
            "deprivation_indices": indices,
            "sources": {**pop["sources"], **{k: v for k, v in dep.items()}},
            "not_covered": [
                {"jurisdiction": "us", "reason": _NO_DATA_REASONS["us"]},
                {"jurisdiction": "uk-sct", "reason": _NO_DATA_REASONS["uk-sct"]},
                {"jurisdiction": "uk-nir", "reason": _NO_DATA_REASONS["uk-nir"]},
                {
                    "ground": "ethnicity",
                    "reason": "packaged for England and Wales only (ONS Census 2021)",
                },
                {
                    "jurisdiction": "ch",
                    "ground": "deprivation",
                    "reason": "the Swiss socio-economic position index (Swiss-SEP) is licensed for research under contract only",
                },
            ],
        }
    )


@lru_cache(maxsize=None)
def _load_deprivation_file(rel: str) -> Dict[str, int]:
    # Plain CSV, not gzip: the publish-boundary scan must be able to read every
    # shipped file, and a compressed one would ship unchecked.
    with open(_DATA / rel, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return {row["area_code"]: int(row["decile"]) for row in reader}


def deprivation_index(index_id: str) -> Dict[str, Any]:
    """One packaged deprivation index: its area-to-decile map and source record.

    ``index_id`` is one of the ids :func:`reference_catalogue` lists
    (``england_iod2025``, ``wales_wimd2025``, ``scotland_simd2020v2``,
    ``germany_gisd_gemeinde``, ``germany_gisd_kreis``, ``germany_gisd_plz_5``).
    Deciles are returned as published, so ``most_deprived_decile`` says which end
    is the most deprived (1 for the UK indices, 10 for GISD).
    """
    recs = _deprivation_records()["indices"]
    if index_id not in recs:
        raise ValueError(f"no packaged deprivation index {index_id!r}; one of {sorted(recs)}")
    # Deep, for the same reason as reference_shares' source record: the nested
    # licence of a shallow copy is the cached one.
    rec = copy.deepcopy(recs[index_id])
    rec["deciles"] = dict(_load_deprivation_file(rec["file"]))
    rec["id"] = index_id
    return rec
