"""Legal-admissibility classifier.

Reads curated JSON rule packs from ``data/`` and classifies dataset columns
against a (use_case x jurisdiction) pair. Universal at runtime: always
returns a block, even when the pack is missing -- the block reports its
own coverage state (``covered`` / ``partial`` / ``uncovered``) so the
caller can render an honest finding.

Source of truth: the curated JSON packs. No LLM is consulted at runtime.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_DATA_DIR = Path(__file__).resolve().parent / "data"
_RULES_DIR = _DATA_DIR / "rules"

LEGAL_DATA_REVISION = "2026-05-20"

#: What an unnamed column is called in ``unmappedColumns``. A fixed label, not
#: ``str(value)``: the doors of absence print as "None", "nan" and "<NA>", and a
#: column named after the absence of a name has no place in a legal block.
_UNNAMED_COLUMN = "(unnamed column)"

#: Said on every block: what a finding rests on.
_INFERENCE_BASIS = (
    "Each finding is inferred from the column NAME alone; the column's values were not "
    "read. A name can match an attribute the column does not hold (for example "
    "'race_time_seconds' matches ethnicity), so confirm what a column contains before "
    "acting on its status."
)

# Order matters: most-restrictive verdict among matching packs wins.
#
# R-9, 2026-09-09. ``unknown`` (the column mapped to a sensitive attribute but
# no rule pack has an entry for it, so its legal status was never determined)
# was not in this table and fell to the default rank 0, BELOW ``allowed``. In
# a list sorted most-severe-first the columns nobody checked the law for sat
# beneath the one confirmed legally fine, and none of the summary counters
# mentioned them. Unresolved is more urgent than resolved-fine: ``unknown`` is
# a fourth state that sorts above ``allowed`` and has its own counter. A
# status word outside this vocabulary is likewise undetermined and ranks with
# ``unknown``; it is never ranked as a determined verdict.
_STATUS_PRIORITY = {
    "forbidden": 5,
    "restricted": 4,
    "monitoring_only": 3,
    "unknown": 2,
    "allowed": 1,
    "info": 0,
}
_KNOWN_STATUSES = frozenset(_STATUS_PRIORITY)


@lru_cache(maxsize=1)
def _load_taxonomy() -> Dict[str, Any]:
    with open(_DATA_DIR / "taxonomy.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def _load_use_cases() -> Dict[str, Any]:
    with open(_DATA_DIR / "use_cases.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=64)
def load_rules(use_case: str, jurisdiction: str) -> Optional[Dict[str, Any]]:
    """Load a rule pack; resolves `inherits:` chains. Returns None if absent.

    Raises:
        ValueError: If the `inherits:` chain contains a cycle.
    """
    return _load_rules_chain(use_case, jurisdiction, ())


def _load_rules_chain(
    use_case: str,
    jurisdiction: str,
    visited: Tuple[str, ...],
) -> Optional[Dict[str, Any]]:
    """Resolve one pack plus its parents, tracking visited pack ids.

    The visited tuple exists to fail loudly on cyclic `inherits:` references
    in curated packs, which previously recursed until RecursionError.
    """
    pack_id = f"{use_case}.{jurisdiction}"
    if pack_id in visited:
        chain = " -> ".join((*visited, pack_id))
        raise ValueError(f"Cyclic 'inherits' chain in legal rule packs: {chain}")
    path = _RULES_DIR / f"{pack_id}.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        pack = json.load(fh)
    parent_ref = pack.get("inherits")
    if parent_ref:
        try:
            p_use, p_jur = parent_ref.split(".", 1)
        except ValueError:
            p_use, p_jur = use_case, parent_ref
        parent = _load_rules_chain(p_use, p_jur, (*visited, pack_id)) or {}
        merged_rules = dict((parent.get("rules") or {}))
        merged_rules.update(pack.get("rules") or {})
        pack = dict(pack)
        pack["rules"] = merged_rules
    return pack


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _absent_free_text(value: Any) -> bool:
    """True when a free-text field carries NO value, through any of its doors.

    ``if not domain`` answers None and the empty string; the other four doors
    reach ``_normalise`` and die there. Measured 2026-09-30:
    ``map_domain_to_use_case(float("nan"))`` raised ``AttributeError: 'float'
    object has no attribute 'lower'``, ``map_jurisdiction(pd.NA)`` raised
    ``TypeError: boolean value of NA is ambiguous`` from the ``if not`` itself,
    and an int or a bool raised the same AttributeError. A missing cell in a CSV
    or a nullable pandas column is exactly how a domain and a jurisdiction
    arrive, so all four are ordinary input.

    THE ANSWER IS THE ONE ``None`` ALREADY GETS, not a new policy: an absent
    domain maps to the ``generic`` use case and an absent jurisdiction maps to
    ``None``, which ``classify_columns`` already renders as coverage
    "uncovered". Nothing that worked changes; four crashes become the existing
    honest answer. A non-string that is NOT absent (an int, a bool) is also
    treated as no value rather than stringified, because ``str(123)`` would be
    matched against the keyword lists as though someone had typed it.
    """
    if isinstance(value, str):
        return not value.strip()
    if value is None:
        return True
    try:
        import pandas as _pd

        if bool(_pd.isna(value)):
            return True
    except (TypeError, ValueError, ImportError):
        pass
    # Anything else is not free text at all.
    return True


#: What :func:`map_domain_to_use_case` returns for a domain it could not place.
#: No rule pack carries this id, so :func:`classify_columns` falls back to the
#: cross-sector ``generic`` pack and reports coverage "partial", never "covered".
UNCLASSIFIED_USE_CASE = "unclassified"


def _words(text: str) -> List[str]:
    return [w for w in _normalise(text).split("_") if w]


def _keyword_at(words: Sequence[str], keyword: Sequence[str], plural: bool) -> List[int]:
    """Start positions where ``keyword``'s words appear as consecutive WHOLE words."""
    k = len(keyword)
    hits = []
    for start in range(len(words) - k + 1):
        if all(
            words[start + i] == keyword[i] or (plural and words[start + i] == keyword[i] + "s")
            for i in range(k)
        ):
            hits.append(start)
    return hits


def _without(words: Sequence[str], phrases: Sequence[str]) -> List[str]:
    """``words`` with every whole-word occurrence of each phrase blanked out.

    G2-14 (1 Dec 2026). A keyword that is a proper word of the domain or the
    place can still be part of a NAME that means something else: 'wales' in
    "New South Wales", 'england' in "New England", 'credit' in "carbon credit
    trading". Blanking the phrase first keeps every other use of the keyword.
    """
    out = list(words)
    for phrase in phrases:
        ph = _words(phrase)
        for start in _keyword_at(out, ph, plural=True) if ph else []:
            for i in range(start, start + len(ph)):
                out[i] = ""
    return out


def map_domain_to_use_case(domain: Optional[str]) -> str:
    """Map a Pulse `domain` string to a known use_case id.

    An absent domain, through any of its doors, is the `generic` use case. See
    :func:`_absent_free_text`. A domain that names no known use case is
    :data:`UNCLASSIFIED_USE_CASE` ("unclassified"), so the block says the
    domain was not placed instead of applying cross-sector rules as though it
    had been.

    WHOLE WORDS, NEVER SUBSTRINGS (P2-23, 2026-11-29). The keywords used to
    match anywhere inside the normalised text, first hit in file order with
    recruitment first, so "tenant screening", "cancer screening", "chronic
    disease management" ("hr" inside "chronic"), "unemployment benefits"
    ("employ") and "anthropology research" all became recruitment and the
    block applied employment law to a housing, healthcare or welfare model.
    A keyword now matches only as whole words of the domain (a plural "s" is
    allowed), and the ambiguous bare word "screening" is no longer a
    recruitment keyword.

    THE OTHER AMBIGUOUS BARE WORDS (G2-14, 2026-12-01). "support ticket
    triage" read as healthcare, "premium subscription churn" as insurance,
    "emergency admission forecasting" as education, "carbon credit trading"
    as lending, "content policing" as criminal justice and "talent show
    voting" as recruitment. 'premium' is gone (an insurance premium says
    "insurance"); 'triage', 'admission', 'policing' and 'talent' match alone
    only as the WHOLE domain (``whole_domain_keywords``) and otherwise only in
    a phrase that places them ("emergency triage", "college admissions",
    "predictive policing", "talent acquisition"); 'credit' and 'benefit' keep
    matching except inside the phrases listed in ``domain_exclusions``
    ("carbon credit", "cost benefit").

    A WORD SEVERAL FIELDS SHARE DOES NOT PICK ONE (G2-R audit, 2026-12-01).
    Excluding phrases one at a time left the class open: 'applicant' was a
    recruitment keyword tried first, so "loan applicant scoring", "rental
    applicant screening" and "university applicant ranking" got employment
    law; "vehicle diagnostics" and "fleet health" got healthcare law, "tool
    hire" recruitment and "drug targeting" advertising. On the labelled set in
    tests/fixtures/legal_place_and_domain_labelled_set.json, 25 of 81 domains
    mapped to the wrong field. The rule is now positive: a field is named by
    its own words ('loan', 'tenant', 'patient', 'recruitment', or a phrase such
    as "job applicant", "mental health", "ad targeting"), and 'applicant',
    'hire', 'health', 'diagnosis'/'diagnostics' and 'targeting' are words the
    fields share, which decide only when they are the whole domain ("health",
    "hire") and otherwise leave the domain to the field words beside them.
    """
    if _absent_free_text(domain):
        return "generic"
    # _absent_free_text returns False only for a non-blank str, so domain is a
    # str here. The assert states that for the type checker; it cannot fire.
    assert isinstance(domain, str)
    # ONE EMPLOYMENT RULE, NOT TWO (G2 integration, 2026-12-01). The recruitment
    # keywords here and adverse_impact.is_employment_domain disagreed on 52 of the
    # 217 development domains of tests/fixtures/employment_domain_labelled_set.json
    # ("patient recruitment" and "car hiring" got employment law; "staff
    # selection", "lay-offs" and "Automated CV / applicant screening" got none), so
    # one Pulse run applied the four-fifths rule and not the employment rule pack,
    # or the reverse. Recruitment is now exactly what is_employment_domain says.
    from ..preprocessing.bias_detection.adverse_impact import is_employment_domain

    if is_employment_domain(domain):
        return "recruitment"
    all_words = _words(domain)
    for entry in _load_use_cases()["use_cases"]:
        if entry["id"] == "recruitment":
            continue
        words = _without(all_words, entry.get("domain_exclusions", []))
        for kw in entry.get("domain_keywords", []):
            kw_words = _words(kw)
            if kw_words and _keyword_at(words, kw_words, plural=True):
                return entry["id"]
        for kw in entry.get("whole_domain_keywords", []):
            kw_words = _words(kw)
            if (
                kw_words
                and len(kw_words) == len(all_words)
                and _keyword_at(all_words, kw_words, plural=True)
            ):
                return entry["id"]
    return UNCLASSIFIED_USE_CASE


#: The fifty states and the District of Columbia, written out. Georgia is left
#: out: it is also a country, so "Tbilisi, Georgia" is not a US address.
_US_STATE_NAMES = frozenset(
    (
        "alabama alaska arizona arkansas california colorado connecticut delaware "
        "florida hawaii idaho illinois indiana iowa kansas kentucky louisiana maine "
        "maryland massachusetts michigan minnesota mississippi missouri montana "
        "nebraska nevada ohio oklahoma oregon pennsylvania tennessee texas utah "
        "vermont virginia washington wisconsin wyoming"
    ).split()
) | frozenset(
    (
        "new hampshire",
        "new jersey",
        "new mexico",
        "new york",
        "north carolina",
        "north dakota",
        "rhode island",
        "south carolina",
        "south dakota",
        "west virginia",
        "district of columbia",
    )
)

#: US postal state codes that are no ISO 3166 country code. The other 26 (AL,
#: AR, AZ, CA, CO, DE, GA, ID, IL, IN, KY, LA, MA, MD, ME, MN, MO, MS, MT, NC,
#: NE, PA, SC, SD, TN, VA) are also a country's code: Albania, Argentina, ...,
#: Germany, ..., the Vatican. Together the two lists hold all 51 codes (the
#: fifty states and DC); ND was in neither until the G2-R2 audit (2026-12-01),
#: so "Fargo, ND" read as no place and "Wales, ND" as the United Kingdom.
_US_ONLY_STATE_CODES = frozenset(
    "AK CT DC FL HI IA KS MI ND NH NJ NM NV NY OH OK OR RI TX UT VT WA WI WV WY".split()
)
_US_AND_COUNTRY_CODES = frozenset(
    "AL AR AZ CA CO DE GA ID IL IN KY LA MA MD ME MN MO MS MT NC NE PA SC SD TN VA".split()
)

#: What :func:`_us_state_of` returns for a code that names two places.
_TWO_PLACES = "two places"

#: The jurisdiction ids that are the United States.
_US_JURISDICTIONS = ("us-federal", "us-ca", "us-ny")

#: New York City written as a component of its own: it is in New York State.
#: Read here so that the NYC Local Law 144 reader and the rule pack agree.
_NEW_YORK_CITY = ("nyc", "new york city")

_ZIP_AT_END = re.compile(r"\s+\d{5}(?:-\d{4})?$")


def _address_components(text: str) -> List[str]:
    """The comma-separated components of an address, a trailing ZIP code and full stop set aside."""
    parts = []
    for part in text.split(","):
        part = _ZIP_AT_END.sub("", part.strip()).strip().rstrip(".").strip()
        if part:
            parts.append(part)
    return parts


def _state_code(token: str) -> Optional[str]:
    """The US postal code ``token`` spells, in any case and with or without dots ("D.C.")."""
    code = token.replace(".", "").upper()
    return code if code in _US_ONLY_STATE_CODES or code in _US_AND_COUNTRY_CODES else None


def _us_state_of(component: str, after_place: bool) -> Optional[str]:
    """The US state one address component names, :data:`_TWO_PLACES`, or None.

    A state written out is the WHOLE component ("Texas", not "Baja California"
    or "Sierra Nevada"). A postal code is read in any case, as the whole
    component after a place ("Wilmington, de") or as the last word of a
    component that names a place before it ("Wilmington DE", "Las Vegas NV");
    a code standing alone ("TX") is not an address. A code that is also a
    country's code names two places.
    """
    name = " ".join(_words(component))
    if name in _US_STATE_NAMES:
        return name
    tokens = component.split()
    code = None
    if len(tokens) == 1 and after_place:
        code = _state_code(tokens[0])
    elif len(tokens) > 1:
        code = _state_code(tokens[-1])
    if code is None:
        return None
    return code if code in _US_ONLY_STATE_CODES else _TWO_PLACES


def _country_of(component: str, codes: bool) -> Optional[str]:
    """The country (or union) one address component names, or None.

    Names written out ("USA", "United States", "Germany", "Deutschland") when
    ``codes`` is False; the two-letter codes ("US", "DE", "CH", "UK", "BR",
    "EU"), as the first or last word of the component only, when it is True.
    "America" is the United States when it is the whole component ("Chicago,
    America"); "Latin America" and "South America" are regions. The US state
    packs (us-ca, us-ny) are not countries and are read by the caller.
    """
    words = [w for w in _words(component) if w != "the"]
    if not codes and words == ["america"]:
        return "us-federal"
    exclusions: Dict[str, List[str]] = _load_use_cases().get("jurisdiction_exclusions", {})
    keywords: Dict[str, List[str]] = _load_use_cases().get("jurisdiction_keywords", {})
    # Prefer longer, more specific keywords first.
    flat: List[Tuple[str, str]] = sorted(
        ((jid, kw) for jid, kws in keywords.items() if jid not in ("us-ca", "us-ny") for kw in kws),
        key=lambda t: -len(t[1]),
    )
    for jid, kw in flat:
        kw_words = _words(kw)
        is_code = len(kw_words) == 1 and len(kw_words[0]) == 2
        if not kw_words or is_code != codes:
            continue
        ws = _without(words, exclusions.get(jid, []))
        hits = _keyword_at(ws, kw_words, plural=False)
        if is_code:
            hits = [h for h in hits if h in (0, len(ws) - 1)]
        if hits:
            return jid
    return None


def _us_state_pack(state: Optional[str]) -> str:
    """us-ca or us-ny for the state this package carries a pack for, us-federal otherwise."""
    if state in ("california", "CA"):
        return "us-ca"
    if state in ("new york", "NY"):
        return "us-ny"
    return "us-federal"


def _address_jurisdiction(text: str) -> Optional[str]:
    """The jurisdiction id one address names, read from its LAST component backwards.

    THE ONE ADDRESS RULE (G2-R2 audit, 2026-12-01). The last comma-separated
    component decides, in this order: a country written out ("USA", "United
    States", "Germany", "Deutschland", "America" alone); then a US state,
    written out as the whole component or as its postal code, in any case and
    with or without a comma ("Wilmington DE", "wilmington, de"), a code that
    is also a country's code naming two places (None); then a two-letter
    country code ("Berlin, CH"). Once a country is read the earlier components
    are ignored ("England, Arkansas, USA" is the US, "Washington, Tyne and
    Wear, UK" the UK), except that a US address takes us-ca or us-ny from the
    state in the component before the country ("Oakland, CA, USA"). A last
    component that names none of these is a country or region the package
    does not read ("Montana, Bulgaria", "London, Ontario"): None, never a
    keyword found earlier in the text.

    Shared by :func:`map_jurisdiction` and by the readers that ask whether a
    jurisdiction is the United States (``_names_united_states`` in
    ``preprocessing.bias_detection.adverse_impact``), so the rule pack, the
    EEOC framing and the NYC Local Law 144 table cannot read one address two
    ways.
    """
    if _absent_free_text(text):
        return None
    assert isinstance(text, str)
    state_packs: Dict[str, List[str]] = _load_use_cases().get("jurisdiction_keywords", {})
    whole = _normalise(text)
    for jid in ("us-ca", "us-ny"):
        if whole in {_normalise(kw) for kw in state_packs.get(jid, [])}:
            return jid
    parts = _address_components(text)
    if not parts:
        return None
    last = parts[-1]
    country = _country_of(last, codes=False)
    if country is None:
        state = _us_state_of(last, after_place=len(parts) > 1)
        if state == _TWO_PLACES:
            return None
        if state is not None:
            return _us_state_pack(state)
        if " ".join(_words(last)) in _NEW_YORK_CITY:
            return "us-ny"
        country = _country_of(last, codes=True)
    if country != "us-federal":
        return country
    # A US address: the state, when one is named, is the component before
    # ("Oakland, CA, USA"), where a code names no other country.
    if len(parts) >= 2:
        before = parts[-2]
        state = _us_state_of(before, after_place=len(parts) > 2)
        if state == _TWO_PLACES:
            state = before.split()[-1].replace(".", "").upper()
        if _us_state_pack(state) != "us-federal":
            return _us_state_pack(state)
    # Or a state pack's name written out elsewhere in a US text ("US: New
    # York", "Albany New York USA"); its codes are not read here.
    all_words = _words(text)
    for jid in ("us-ca", "us-ny"):
        for kw in state_packs.get(jid, []):
            kw_words = _words(kw)
            if (len(kw_words) > 1 or len(kw_words[0]) > 2) and _keyword_at(
                all_words, kw_words, plural=False
            ):
                return jid
    return "us-federal"


def map_jurisdiction(jurisdiction: Optional[str]) -> Optional[str]:
    """Map a free-text jurisdiction to a known id (us-federal/eu/de/...).

    An absent jurisdiction, through any of its doors, is None, which
    :func:`classify_columns` renders as coverage "uncovered". See
    :func:`_absent_free_text`.

    WHOLE WORDS, AND A TWO-LETTER CODE ONLY WHERE A CODE IS WRITTEN (P2-23,
    2026-11-29). The keywords used to match as substrings of the normalised
    text, so a country with no rule pack got another country's law and the
    block called it covered: Austria, Russia, Belarus and Cyprus read as
    us-federal ("us" inside them), Sweden, Denmark and Bangladesh as de, China,
    Chile and Czechia as ch, Ukraine as uk, Brunei and Gibraltar as br. A name
    now matches only as whole words of the text, and a two-letter code ("us",
    "de", "ch", "uk", "br", "eu") only as the first or last word ("US",
    "US federal", "Berlin, DE"), never in the middle, where "de" is a
    preposition ("Republica de Chile"). The bare word "america" is no longer
    a keyword: "South America" is not the United States. Longer keywords are
    still tried first, so "New York, US" reads as us-ny.

    G2-14 (2026-12-01): the same defect through three more words. "Sydney,
    New South Wales" and "New England" read as uk, and "Serbia, Europe" and
    "Eastern Europe" as eu, each then "covered" under UK or EU law. The bare
    word "europe" is no longer an eu keyword (Europe is not the Union), and
    the phrases in ``jurisdiction_exclusions`` are taken out of the text
    before that jurisdiction's keywords are matched, so "Wales" and "Cardiff,
    Wales" still read as uk.

    THE LAST PART OF AN ADDRESS NAMES ITS COUNTRY (G2-R audit, 2026-12-01). A
    keyword anywhere in the text decided, so "Wilmington, DE" read as Germany
    and classify_columns called it covered under German law, and "Wales,
    Alaska", "England, Arkansas" and "Scotland, South Dakota" read as uk. A
    place is written from the narrowest unit to the widest, so when its last
    comma-separated part is a US state, written out (:data:`_US_STATE_NAMES`)
    or as a postal code that names nothing else (:data:`_US_ONLY_STATE_CODES`,
    "Austin, TX"), the place is in the United States: us-ca or us-ny where the
    text names those, us-federal otherwise. A postal code that is ALSO a
    country code ("DE" is Delaware and Germany, "CA" California and Canada, "GA"
    Georgia and Gabon) names two places after a town, so "Wilmington, DE" and
    "Berlin, DE" alike map to None (uncovered); the code standing alone ("DE")
    and the country written out ("Berlin, Germany") still map.

    ONE ADDRESS RULE, READ FROM THE LAST COMPONENT (G2-R2 audit, 2026-12-01).
    The last-part rule above was a state check placed before a keyword search
    over the whole text, so a country written AFTER the state reopened it
    ("England, Arkansas, USA" read uk, "Germany, Indiana, USA" de), ND was in
    neither code list ("Wales, ND" read uk), and a code without a comma or in
    lower case ("Wilmington DE", "wilmington, de") read as Germany. The whole
    reading is now :func:`_address_jurisdiction`: an explicit country in the
    last component decides first, then a US state or its postal code (in any
    case, with or without a comma), then a country code; earlier components
    are not searched for keywords. The readers that ask whether a
    jurisdiction is the United States go through the same rule.
    """
    if _absent_free_text(jurisdiction):
        return None
    # _absent_free_text returns False only for a non-blank str, so jurisdiction
    # is a str here. The assert states that for the type checker; it cannot fire.
    assert isinstance(jurisdiction, str)
    return _address_jurisdiction(jurisdiction)


def _token_matches(column_token: str, alias_token: str) -> bool:
    """One word of a column name against one word of an alias.

    Equal, or the alias word plus a plural ``s`` (``beliefs``, ``unions``).
    Nothing looser: a word that merely CONTAINS the alias word is a different
    word (``wage`` is not ``age``).
    """
    return column_token == alias_token or column_token == alias_token + "s"


def _alias_in_tokens(column_tokens: Sequence[str], alias_tokens: Sequence[str]) -> bool:
    """True when the alias's words appear as consecutive WHOLE words of the column."""
    k = len(alias_tokens)
    if k == 0 or k > len(column_tokens):
        return False
    for start in range(len(column_tokens) - k + 1):
        if all(_token_matches(column_tokens[start + i], alias_tokens[i]) for i in range(k)):
            return True
    return False


def _match_column_to_attribute(col_name: str) -> Optional[str]:
    """Return canonical attribute id for a column name, or None.

    WHOLE WORDS, NEVER SUBSTRINGS. Measured 2026-11-01 on the substring
    matcher this replaces (an alias anywhere inside the name, or the name
    anywhere inside an alias, first hit in taxonomy order): ``primary_language``,
    ``language_score``, ``wage``, ``manager``, ``average_score``, ``page_views``,
    ``percentage`` and ``heritage`` were all reported as Age, because "age" sits
    inside each of them and Age comes second in the taxonomy; ``id`` was
    reported as Gender identity, because "id" sits inside "gender_identity";
    ``reunion_count`` as Trade-union membership. A Swiss recruitment check
    listed a language column as an age column. The column name is split into
    words by the shared tokeniser
    (``vfairness._names``: snake, kebab, space and camelCase, accent-folded),
    and an alias matches only when all of its words appear as consecutive
    whole words of the column. When several aliases match, the one with the
    most words wins (``gender_identity`` over ``gender``), then the longer
    alias, then taxonomy order.

    A name written as one unbroken word (``applicantage``) no longer matches an
    alias inside it. That is deliberate: the same rule is what kept ``wage``
    and ``manager`` out, and an unmatched column is reported in
    ``unmappedColumns``, where a reader sees it, rather than under a wrong
    attribute.
    """
    from vfairness._names import name_token_list

    column_tokens = name_token_list(col_name)
    if not column_tokens:
        return None
    best: Optional[Tuple[int, int, int]] = None
    best_id: Optional[str] = None
    for order, attr in enumerate(_load_taxonomy()["attributes"]):
        for alias in attr.get("aliases", []):
            alias_tokens = name_token_list(alias)
            if not _alias_in_tokens(column_tokens, alias_tokens):
                continue
            # Higher is better: more words, longer alias, earlier in the taxonomy.
            score = (len(alias_tokens), len("".join(alias_tokens)), -order)
            if best is None or score > best:
                best, best_id = score, attr["id"]
    return best_id


def classify_columns(
    columns: Sequence[str],
    use_case: Optional[str],
    jurisdiction: Optional[str],
) -> Dict[str, Any]:
    """Classify a column list against `(use_case, jurisdiction)`.

    Returns a JSON-serialisable block with shape::

        {
          coverage: "covered" | "partial" | "uncovered",
          useCase: str,
          jurisdiction: str | None,
          jurisdictionId: str | None,
          sourceRevision: str,
          findings: [
            {column, attributeId, attributeLabel, status, legalBasis, carveOut?, notes?, lifecycle?}
          ],
          summary: {forbidden, restricted, monitoringOnly, allowed, unknown},
          unmappedColumns: [str, ...]
        }

    ``summary.unknown`` counts findings whose legal status was NOT determined
    (no rule-pack entry for the attribute in the active jurisdiction, or a
    status word outside the pack vocabulary). It is a could-not-check count,
    never part of ``allowed``, and the findings it counts sort above
    ``allowed`` because an unresolved status is more urgent than a resolved
    clean one.

    EVERY FINDING IS AN INFERENCE FROM THE COLUMN NAME (P2-23, 2026-11-29).
    The values of a column are never read, so "pregnancy_test_sales" is
    reported under pregnancy and "race_time_seconds" under ethnicity. Each
    finding carries ``inferredFrom: "column_name"`` and the block carries
    ``inferenceBasis`` saying so, so no reader takes a name match for a fact
    about the data.

    ``jurisdiction`` echoes the caller's text only when it is a non-blank
    string; an absent one (None, NaN, pd.NA, ...) is reported as None, the
    unresolved state, so the block stays JSON-serialisable. ``useCase``
    "unclassified" (see :func:`map_domain_to_use_case`) applies the generic
    pack only and is reported as coverage "partial" with ``useCaseNote``.
    """
    # A BARE STRING IS A Sequence[str], AND NEVER THE INTENT. Measured
    # 2026-09-30: ``classify_columns("race", "recruitment", "us")`` iterated the
    # CHARACTERS and reported four findings over the columns 'r', 'a', 'c' and
    # 'e', each counted into ``summary.unknown``, so a caller who passed one
    # column name instead of a list got a legal block about four columns that do
    # not exist. The annotation cannot catch it; this can.
    if isinstance(columns, str):
        raise TypeError(
            "classify_columns(columns=...) takes a SEQUENCE of column names and was given a "
            f"single string {columns!r}. Iterating it would classify its characters as "
            f"{len(columns)} separate columns. Pass [{columns!r}]."
        )
    use_case = use_case if isinstance(use_case, str) and use_case.strip() else "generic"
    jurisdiction_id = map_jurisdiction(jurisdiction)

    primary_pack: Optional[Dict[str, Any]] = None
    fallback_pack: Optional[Dict[str, Any]] = None
    coverage = "uncovered"
    if jurisdiction_id:
        primary_pack = load_rules(use_case, jurisdiction_id)
        fallback_pack = load_rules("generic", jurisdiction_id)
        if primary_pack:
            coverage = "covered"
        elif fallback_pack:
            coverage = "partial"

    rules_primary: Dict[str, Any] = (primary_pack or {}).get("rules", {}) if primary_pack else {}
    rules_fallback: Dict[str, Any] = (fallback_pack or {}).get("rules", {}) if fallback_pack else {}

    taxonomy_map = {a["id"]: a for a in _load_taxonomy()["attributes"]}

    findings: List[Dict[str, Any]] = []
    unmapped: List[str] = []
    counts = {"forbidden": 0, "restricted": 0, "monitoringOnly": 0, "allowed": 0, "unknown": 0}

    for col in columns:
        # A column name that IS the absence of a name cannot be matched against
        # the taxonomy, and `_normalise(None)` raised AttributeError from inside
        # the matcher, so one missing header took the whole legal block down.
        # It is reported as unmapped under a fixed placeholder rather than
        # stringified: `str(None)` would put a column called "None" in the block
        # a lawyer reads. Same six doors as everywhere else in this library.
        if _absent_free_text(col):
            unmapped.append(_UNNAMED_COLUMN)
            continue
        attr_id = _match_column_to_attribute(col)
        if attr_id is None:
            unmapped.append(col)
            continue
        rule = rules_primary.get(attr_id) or rules_fallback.get(attr_id)
        if not rule:
            # Mapped to an attribute but no rule pack opinion -- emit a soft
            # finding so the user still sees that a sensitive-looking column
            # exists.
            attr_label = taxonomy_map.get(attr_id, {}).get("label", attr_id)
            findings.append(
                {
                    "column": col,
                    "attributeId": attr_id,
                    "attributeLabel": attr_label,
                    "status": "unknown",
                    "legalBasis": None,
                    "inferredFrom": "column_name",
                    "notes": "No rule pack entry for this attribute in the active jurisdiction.",
                }
            )
            # R-9. Counted, never silently absent: this column's legal status
            # is undetermined, which is not the same as allowed.
            counts["unknown"] += 1
            continue
        attr_label = taxonomy_map.get(attr_id, {}).get("label", attr_id)
        status = rule.get("status", "unknown")
        finding = {
            "column": col,
            "attributeId": attr_id,
            "attributeLabel": attr_label,
            "status": status,
            "legalBasis": rule.get("legal_basis"),
            "inferredFrom": "column_name",
        }
        if rule.get("carve_out"):
            finding["carveOut"] = rule["carve_out"]
        if rule.get("lifecycle"):
            finding["lifecycle"] = rule["lifecycle"]
        if rule.get("notes"):
            finding["notes"] = rule["notes"]
        findings.append(finding)
        if status == "forbidden":
            counts["forbidden"] += 1
        elif status == "restricted":
            counts["restricted"] += 1
        elif status == "monitoring_only":
            counts["monitoringOnly"] += 1
        elif status == "allowed":
            counts["allowed"] += 1
        elif status == "unknown" or status not in _KNOWN_STATUSES:
            # R-9. A pack entry without a recognised status determined nothing.
            counts["unknown"] += 1

    # Stable ordering: most-severe first, then column name. An undetermined
    # status ranks as ``unknown`` (above ``allowed``), never as rank 0. R-9.
    findings.sort(
        key=lambda f: (
            -_STATUS_PRIORITY.get(f.get("status", ""), _STATUS_PRIORITY["unknown"]),
            f["column"],
        )
    )

    block: Dict[str, Any] = {
        "coverage": coverage,
        "useCase": use_case,
        # Absence through any door is None (unresolved), never the raw value:
        # pd.NA made json.dumps of this "JSON-serialisable" block raise.
        "jurisdiction": jurisdiction if not _absent_free_text(jurisdiction) else None,
        "jurisdictionId": jurisdiction_id,
        "sourceRevision": (primary_pack or fallback_pack or {}).get(
            "source_revision", LEGAL_DATA_REVISION
        ),
        "findings": findings,
        "summary": counts,
        "unmappedColumns": unmapped,
        "inferenceBasis": _INFERENCE_BASIS,
    }
    if use_case == UNCLASSIFIED_USE_CASE:
        block["useCaseNote"] = (
            "The domain did not name a known use case, so only the cross-sector (generic) "
            "rules of the jurisdiction were applied; sector-specific law was not checked."
        )
    return block
