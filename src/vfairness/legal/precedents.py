"""One jurisdiction-keyed store of documented precedent, shared by the library and Pulse (G-45).

The library's domain banner (``domain_historical_context``) and Pulse's
historical-context block used to keep two separate tables, both US-centred, and
the jurisdiction a caller passed was echoed and selected nothing. Both now read
``legal/data/precedents/``: one JSON file per domain and jurisdiction
(``hiring.ch.json``, ``hiring.europe.json``, ``lending.us.json``), laid out like
the admissibility rules beside it, plus ``domains.json`` with each domain's label
and the guidance text Pulse shows.

Each entry is structured: ``claim``, ``grounds``, ``jurisdiction``,
``countries``, ``sector``, ``kind``, ``effect_size`` and a ``source`` with its
citation and, for any effect size, the URL and the table or page it was read
from. A claim without a source is refused when the store loads, and so is an
effect size without a URL and a locator: the store cannot ship an unsourced
precedent, and a test plants one to prove it.

The European and Swiss entries cite effect sizes from published articles
(Lippens, Vermeiren and Baert 2021; Quillian et al. 2019; Hangartner, Kopp and
Siegenthaler 2021). The registers behind them are not reused: their data
licences were not checked.

Jurisdiction tags: a country code (``ch``, ``de``, ``fr``, ``se``, ``uk``), ``eu``
(EU law), ``europe`` (evidence pooled across European countries), ``us``,
``us-ny``, and ``international`` (evidence from several continents, which applies
wherever it is read, tagged as such).
"""

from __future__ import annotations

import json
import math
import numbers
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

__all__ = [
    "PRECEDENT_KINDS",
    "validate_precedent_entry",
    "select_precedents",
]

_DIR = Path(__file__).resolve().parent / "data" / "precedents"

#: What an entry may be.
PRECEDENT_KINDS = frozenset(
    {
        "study",
        "meta_analysis",
        "incident",
        "statute",
        "regulation",
        "case_law",
        "guidance",
        "regulator_action",
        "regulator_report",
    }
)

_EU_MEMBERS = frozenset(
    "at be bg cy cz de dk ee el es fi fr hr hu ie it lt lu lv mt nl pl pt ro se si sk".split()
)
_EUROPE_NON_EU = frozenset({"ch", "is", "li", "no", "uk"})
_TAGS = (
    frozenset({"eu", "europe", "international", "us", "us-ny", "us-ca"})
    | _EU_MEMBERS
    | _EUROPE_NON_EU
)
_CONSUMERS = frozenset({"library", "pulse"})

# Store tags the reference-data resolver has no name for (it knows countries,
# not states). Exact names only: a declared jurisdiction it cannot place is
# reported as not resolved, never guessed (P2-23).
_SUBNATIONAL_NAMES = {
    "us-ny": "us-ny",
    "ny-us": "us-ny",
    "new york": "us-ny",
    "new york state": "us-ny",
    "us-ca": "us-ca",
    "ca-us": "us-ca",
    "california": "us-ca",
}


def _finite_number(value: Any) -> bool:
    """A real, finite number: not a bool, not a string, not NaN or infinite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _effect_size_problem(eff: Dict[str, Any]) -> Optional[str]:
    """Why an effect size states no measured value, or None when it states one.

    P2-23 (2026-11-29): the check was ``value is None and not range``, so a
    value of NaN, inf, "", "n/a" or True, or a range of [nan, nan], passed and
    the store shipped an effect size nobody measured as sourced.
    """
    value = eff.get("value")
    rng = eff.get("range")
    if value is not None and not _finite_number(value):
        return f"an effect size whose value {value!r} is not a finite number"
    has_range = not (rng is None or (isinstance(rng, (list, tuple)) and not rng))
    if value is None and not has_range:
        return "an effect size without a value or a range"
    # G2 audit, 2026-12-01: the bounds were checked only when there was no
    # value, so an entry valued 0.5 shipped with a range of [nan, nan], [0.9,
    # 0.1] or 'n/a', and a ci was never checked at all ([nan, nan] shipped).
    # Every pair the entry states is a measured pair or it is refused.
    for name, pair in (("range", rng if has_range else None), ("ci", eff.get("ci"))):
        why = _bounds_problem(name, pair)
        if why:
            return why
        # G2-R audit, 2026-12-01: a value outside its own interval or range
        # shipped ({'value': 0.5, 'ci': [0.1, 0.3]}). The pair is about that value.
        if pair is not None and value is not None and not pair[0] <= value <= pair[1]:
            return (
                f"an effect size whose value {value!r} lies outside its own {name} {list(pair)!r}"
            )
    # The other numbers of the same effect size (G2-R audit, 2026-12-01):
    # ci_level NaN, 1.5, 0 or '95%' and k_experiments NaN or -3 shipped, and a
    # NaN then failed strict JSON in _public_entry. A ci_level is a coverage
    # strictly between 0 and 1 and is stated exactly when a ci is; a count of
    # experiments is a whole number of at least 1. None is "not stated".
    level = eff.get("ci_level")
    if level is not None and not (_finite_number(level) and 0.0 < float(level) < 1.0):
        return f"an effect size whose ci_level {level!r} is not a coverage between 0 and 1"
    if (level is None) != (eff.get("ci") is None):
        return "an effect size with a ci and no ci_level, or a ci_level and no ci"
    k = eff.get("k_experiments")
    if k is not None and not (_finite_number(k) and float(k) >= 1 and float(k).is_integer()):
        return f"an effect size whose k_experiments {k!r} is not a whole number of at least 1"
    return None


def _non_finite_paths(value: Any, path: str = "") -> List[str]:
    """Where in ``value`` a number is NaN or infinite, as dotted paths.

    EVERY NUMBER, NOT A NAMED FEW (G2-R2 audit, 2026-12-01). The checks above
    name the fields an effect size is known to carry, so a NaN or inf anywhere
    else the entry publishes (source.year, an extra effect_size field such as
    'se' or 'n', an item of countries or grounds, sector) passed and then
    failed strict JSON in _public_entry. The entry is walked whole: dicts by
    key, lists and tuples by index. A bool is not a number here.
    """
    if isinstance(value, bool):
        return []
    if isinstance(value, numbers.Real):
        return [] if math.isfinite(value) else [path or "(the entry)"]
    if isinstance(value, dict):
        return [
            p
            for key, item in value.items()
            for p in _non_finite_paths(item, f"{path}.{key}" if path else str(key))
        ]
    if isinstance(value, (list, tuple)):
        return [p for i, item in enumerate(value) for p in _non_finite_paths(item, f"{path}[{i}]")]
    return []


def _bounds_problem(name: str, pair: Any) -> Optional[str]:
    """Why a stated (low, high) pair is not two finite, ordered numbers, or None.

    ``None`` is no pair stated (the packaged store writes ``"ci": null``).
    """
    if pair is None:
        return None
    if (
        not isinstance(pair, (list, tuple))
        or len(pair) != 2
        or not all(_finite_number(v) for v in pair)
    ):
        return f"an effect size whose {name} {pair!r} is not two finite numbers"
    if pair[0] > pair[1]:
        return f"an effect size whose {name} {list(pair)!r} runs backwards"
    return None


def _is_source_url(url: Any) -> bool:
    """An http(s) URL with a host; "see library" or javascript: is not a source."""
    # A space inside ("https://ex ample.com/x") is no address either (G2 audit,
    # 2026-12-01): urlparse still reports a host for it.
    if not isinstance(url, str) or not url.strip() or any(c.isspace() for c in url):
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def validate_precedent_entry(entry: Any) -> List[str]:
    """Everything wrong with one precedent entry; an empty list means it may ship.

    A claim must carry a source with a citation; an effect size must carry the
    URL and the locator (table or page) it was read from and a measure; the
    jurisdiction and kind must be known values; ``used_by`` must name a
    consumer.
    """
    problems: List[str] = []
    if not isinstance(entry, dict):
        return ["the entry is not an object"]
    eid = entry.get("id")
    if not isinstance(eid, str) or not eid.strip():
        problems.append("no id")
    src = entry.get("source")
    citation = src.get("citation") if isinstance(src, dict) else None
    if not isinstance(citation, str) or not citation.strip():
        problems.append("no source citation: an unsourced precedent is refused")
    if entry.get("jurisdiction") not in _TAGS:
        problems.append(f"unknown jurisdiction {entry.get('jurisdiction')!r}")
    if entry.get("kind") not in PRECEDENT_KINDS:
        problems.append(f"unknown kind {entry.get('kind')!r}")
    used = entry.get("used_by")
    if not isinstance(used, list) or not used or not set(used) <= _CONSUMERS:
        problems.append("used_by must list 'library' and/or 'pulse'")
    if not isinstance(entry.get("grounds", []), list):
        problems.append("grounds must be a list")
    claim = entry.get("claim")
    if claim is None and not entry.get("display"):
        problems.append("neither a claim nor a display text")
    if claim is not None and (not isinstance(claim, str) or not claim.strip()):
        problems.append("an empty claim")
    eff = entry.get("effect_size")
    if eff is not None:
        measure = eff.get("measure") if isinstance(eff, dict) else None
        if not isinstance(measure, str) or not measure.strip():
            # A blank measure (" ") names nothing either (G2 audit, 2026-12-01).
            problems.append("an effect size without a measure")
        else:
            why = _effect_size_problem(eff)
            if why:
                problems.append(why)
        locator = src.get("locator") if isinstance(src, dict) else None
        if not isinstance(src, dict) or not src.get("url") or not locator:
            problems.append(
                "an effect size without the source URL and the table or page it was read from"
            )
        else:
            if not _is_source_url(src.get("url")):
                problems.append(f"a source URL {src.get('url')!r} that is not an http(s) URL")
            if not isinstance(locator, str) or not locator.strip():
                problems.append("a source locator that is not a table or page reference")
        if claim is None:
            problems.append("an effect size without the claim it supports")
    if "library" in (used or []) and entry.get("library_role") not in ("citation", "regulatory"):
        problems.append("a library entry needs library_role 'citation' or 'regulatory'")
    for where in _non_finite_paths(entry):
        problems.append(f"a number that is not finite at {where}")
    year = src.get("year") if isinstance(src, dict) else None
    if year is not None and not (
        _finite_number(year) and float(year).is_integer() and 1000 <= year <= 9999
    ):
        problems.append(f"a source year {year!r} that is not a four-digit year")
    # What a result publishes must be strict JSON (the G2-R2 audit's check, kept
    # as the last word so a value of a type nobody listed is refused too).
    if not problems:
        try:
            json.dumps(_public_entry(entry), allow_nan=False)
        except (TypeError, ValueError) as exc:
            problems.append(f"a public form that is not strict JSON ({exc})")
    # default=str: a value JSON cannot write is already a problem above, and the
    # dash scan must not raise over it.
    text = json.dumps(entry, ensure_ascii=False, default=str)
    if chr(0x2014) in text or chr(0x2013) in text:
        problems.append("an em or en dash in the entry")
    return problems


def _load(directory: Path) -> Dict[str, Any]:
    with open(directory / "domains.json", encoding="utf-8") as fh:
        domains_doc = json.load(fh)
    domains: Dict[str, Any] = domains_doc["domains"]
    entries: List[Dict[str, Any]] = []
    seen: Dict[str, str] = {}
    errors: List[str] = []
    for path in sorted(directory.glob("*.*.json")):
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        dom, jur = path.name[: -len(".json")].split(".", 1)
        if doc.get("domain") != dom or doc.get("jurisdiction") != jur:
            errors.append(f"{path.name}: the file name and its domain/jurisdiction disagree")
        if dom not in domains:
            errors.append(f"{path.name}: domain {dom!r} is not in domains.json")
        for e in doc.get("entries", []):
            for p in validate_precedent_entry(e):
                errors.append(f"{path.name} {e.get('id') if isinstance(e, dict) else '?'}: {p}")
            if isinstance(e, dict):
                if e.get("jurisdiction") != jur:
                    errors.append(
                        f"{path.name} {e.get('id')}: jurisdiction differs from the file's"
                    )
                eid = str(e.get("id"))
                if eid in seen:
                    errors.append(f"{path.name} {eid}: id already used in {seen[eid]}")
                seen[eid] = path.name
                entries.append({**e, "domain": dom})
    if errors:
        raise ValueError("precedent store refused: " + "; ".join(errors))
    return {
        "domains": domains,
        "pulse_order": list(domains_doc.get("pulse_order", [])),
        "entries": entries,
    }


@lru_cache(maxsize=1)
def _store() -> Dict[str, Any]:
    return _load(_DIR)


def _resolve(jurisdiction: Any) -> Tuple[Optional[str], Optional[str]]:
    """A store tag for a free-text jurisdiction, or None with the reason.

    NO FALLBACK AFTER A REFUSAL (P2-23, 2026-11-29). When the reference-data
    resolver honestly answered "not one this package has reference data for",
    this fell back to the substring matcher ``map_jurisdiction``, so China
    received Swiss precedent, Russia US case law and Ukraine UK law, each with
    status ``entries``. A refusal now stands. The only names read beside the
    resolver are the exact sub-national ones it does not carry (New York,
    California), which are store tags of their own.
    """
    from ..reference_data import _resolve_jurisdiction

    items = list(jurisdiction) if isinstance(jurisdiction, (list, tuple, set)) else [jurisdiction]
    names = [" ".join(str(i).strip().lower().split()) for i in items if str(i or "").strip()]
    sub = {_SUBNATIONAL_NAMES.get(n) for n in names}
    if names and None not in sub:
        if len(sub) == 1:
            return str(next(iter(sub))), None
        return (
            None,
            f"the jurisdictions {items!r} resolve to several ({sorted(str(s) for s in sub)})",
        )
    key, reason = _resolve_jurisdiction(jurisdiction)
    if key is not None:
        if key.startswith("uk"):
            return "uk", None
        return key, None
    return None, reason


def _applicable(tag: str) -> List[str]:
    if tag in _EU_MEMBERS:
        return [tag, "eu", "europe", "international"]
    if tag == "eu":
        present = sorted({e["jurisdiction"] for e in _store()["entries"]} & _EU_MEMBERS)
        return ["eu", "europe", *present, "international"]
    if tag in _EUROPE_NON_EU:
        return [tag, "europe", "international"]
    if tag in ("us-ny", "us-ca"):
        return [tag, "us", "international"]
    return [tag, "international"]


def _legacy_order(entry: Dict[str, Any]) -> Tuple[int, int, int]:
    """Carried-over entries first, in the order their old table listed them."""
    parts = str(entry.get("id", "")).split("-")
    if len(parts) == 4 and parts[0] in _CONSUMERS and parts[3].isdigit():
        return (0, 0 if parts[2] == "citations" else 1, int(parts[3]))
    return (1, 0, 0)


def _is_empty(jurisdiction: Any) -> bool:
    if jurisdiction is None:
        return True
    if isinstance(jurisdiction, (list, tuple, set)):
        return not any(str(j or "").strip() for j in jurisdiction)
    return not str(jurisdiction).strip()


def select_precedents(
    domain: str,
    jurisdiction: Any = None,
    *,
    consumer: Optional[str] = None,
    grounds: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """The store's entries for one domain that apply to a jurisdiction.

    Args:
        domain: a canonical domain key of the store (``hiring``, ``lending``,
            ``healthcare``, ``justice``, ``education``, ``insurance``).
        jurisdiction: free text, a code or a list. A member state also receives
            EU law and evidence pooled across Europe; ``eu`` also receives the
            member-state entries, each tagged; Switzerland and the UK receive the
            pooled European evidence but not EU law. Empty: every entry, each
            tagged with its jurisdiction, and ``jurisdiction_basis`` says none
            was declared.
        consumer: ``library`` or ``pulse`` to keep the entries that consumer
            shows.
        grounds: keep entries about any of these grounds (``gender``,
            ``race_ethnicity``, ``national_origin``, ``age``, ``disability``,
            ``religion``).

    Returns:
        ``status`` ``entries`` (at least one applies), ``no_entries_for_jurisdiction``
        (the domain is in the store but nothing applies there, which is not
        evidence that no precedent exists), ``jurisdiction_not_resolved`` or
        ``unknown_domain``; with ``entries``, ``jurisdiction`` (the store tag),
        ``applicable_jurisdictions``, ``jurisdiction_basis`` and
        ``jurisdictions_in_store`` (where this domain has entries).
    """
    store = _store()
    if domain not in store["domains"]:
        return {
            "status": "unknown_domain",
            "domain": domain,
            "entries": [],
            "jurisdiction": None,
            "applicable_jurisdictions": [],
            "jurisdictions_in_store": [],
            "jurisdiction_basis": f"{domain!r} is not a domain of the store",
        }
    pool = [e for e in store["entries"] if e["domain"] == domain]
    if consumer is not None:
        pool = [e for e in pool if consumer in e["used_by"]]
    if grounds:
        want = set(grounds)
        pool = [e for e in pool if want & set(e.get("grounds") or [])]
    pool = sorted(pool, key=_legacy_order)
    in_store = sorted({e["jurisdiction"] for e in pool})
    if _is_empty(jurisdiction):
        return {
            "status": "entries" if pool else "no_entries_for_jurisdiction",
            "domain": domain,
            "jurisdiction": None,
            "applicable_jurisdictions": in_store,
            "jurisdiction_basis": (
                "no jurisdiction was declared: entries of every jurisdiction are listed, each "
                "tagged with the jurisdiction it applies to"
            ),
            "jurisdictions_in_store": in_store,
            "entries": pool,
        }
    tag, reason = _resolve(jurisdiction)
    if tag is None:
        return {
            "status": "jurisdiction_not_resolved",
            "domain": domain,
            "jurisdiction": None,
            "applicable_jurisdictions": [],
            "jurisdiction_basis": f"the jurisdiction {jurisdiction!r} was not recognised: {reason}",
            "jurisdictions_in_store": in_store,
            "entries": [],
        }
    applicable = _applicable(tag)
    order = {t: i for i, t in enumerate(applicable)}
    chosen = [e for e in pool if e["jurisdiction"] in order]
    return {
        "status": "entries" if chosen else "no_entries_for_jurisdiction",
        "domain": domain,
        "jurisdiction": tag,
        "applicable_jurisdictions": applicable,
        "jurisdiction_basis": f"declared jurisdiction {jurisdiction!r} read as {tag!r}",
        "jurisdictions_in_store": in_store,
        "entries": chosen,
    }


def _domains() -> Dict[str, Any]:
    return dict(_store()["domains"])


def _pulse_order() -> List[str]:
    return list(_store()["pulse_order"])


def _public_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """The fields of an entry a result carries (no consumer bookkeeping)."""
    src = entry.get("source") or {}
    return {
        "id": entry["id"],
        "jurisdiction": entry["jurisdiction"],
        "countries": list(entry.get("countries") or []),
        "kind": entry["kind"],
        "grounds": list(entry.get("grounds") or []),
        "sector": entry.get("sector"),
        "claim": entry.get("claim"),
        "effect_size": entry.get("effect_size"),
        "source": {
            "citation": src.get("citation"),
            "url": src.get("url"),
            "locator": src.get("locator"),
            "year": src.get("year"),
            "note": src.get("note"),
        },
    }


def _display_text(entry: Dict[str, Any], consumer: str) -> str:
    """The line a consumer lists: the legacy text where one exists, else built."""
    if entry.get("display"):
        return str(entry["display"])
    src = entry.get("source") or {}
    if consumer == "library":
        return str(src["citation"])
    return f"{src.get('short') or src['citation']}: {entry.get('claim')}"
