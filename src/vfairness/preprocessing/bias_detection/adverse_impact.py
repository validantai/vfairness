"""The adverse-impact screen, read under a jurisdictional rule pack.

G-46 (2026-11-22). Two copies of this screen existed and could disagree: the
platform's scan handler computed a lowest-over-highest ratio with a Katz
interval and graded it against 0.80, and Pulse chose a severity framework from
the domain and the jurisdiction, reading an EMPTY jurisdiction as the United
States, so a run that declared nothing was graded as US employment law. Both
now call this module.

A rule pack (JSON under ``vfairness/legal/data/adverse_impact/``) says how a
ratio is read where the system is used:

* ``us_employment``: the four-fifths rule of 29 CFR 1607.4(D), qualified as
  the rule itself qualifies it: a ratio below 0.80 is ``fail`` only when the
  difference is statistically significant after the correction (greater
  differences "may not constitute adverse impact where the differences are
  based on small numbers and are not statistically significant"), and a ratio
  at or above 0.80 whose difference is significant and of at least a small
  practical size (Cohen's h of 0.2) is ``review``. A standard-deviation
  reading (Castaneda v. Partida, fn. 17; Hazelwood, fn. 14) is reported beside
  it and never decides the status.
* ``nyc_ll144``: each group's impact ratio is published; there is no pass mark.
* ``ch``: no fixed disparity threshold; the ratio and its test are reported,
  and a pay gap is routed to the equal-pay method.
* ``eu_uk``: the ratio with its interval and its comparator, read in context.
* ``unspecified``: the 0.80 interval rule as a heuristic, labelled as one.

An empty or unknown jurisdiction resolves to ``unspecified``, never to US
employment.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from vfairness._favourable import resolve_favourable_label as _resolve_favourable_label
from vfairness.exceptions import ConfigurationError

from .statistical import _unknown_group_mask

_PACK_DIR = Path(__file__).resolve().parents[2] / "legal" / "data" / "adverse_impact"

#: The rule packs this library ships.
RULE_PACKS: Tuple[str, ...] = ("us_employment", "nyc_ll144", "ch", "eu_uk", "unspecified")

#: Cohen's h from which a significant difference at or above the pass mark is
#: put up for review under ``us_employment`` (Cohen's "small").
PRACTICAL_H = 0.2

#: The multiple-testing corrections :func:`adverse_impact_screen` applies.
_CORRECTIONS: Tuple[str, ...] = ("benjamini_hochberg", "bonferroni", "none")

_US = {"us", "usa", "u.s.", "u.s.a.", "united states", "united states of america", "us-federal"}
_NYC = {"nyc", "new york city", "us-nyc", "nyc-ll144", "ll144"}
_CH = {"ch", "che", "switzerland", "schweiz", "suisse", "svizzera"}
_EU_UK = {
    "eu",
    "eea",
    "europe",
    "european union",
    "uk",
    "gb",
    "united kingdom",
    "great britain",
    "england",
    "scotland",
    "wales",
    "northern ireland",
    "at",
    "be",
    "bg",
    "hr",
    "cy",
    "cz",
    "dk",
    "ee",
    "fi",
    "fr",
    "de",
    "gr",
    "hu",
    "ie",
    "it",
    "lv",
    "lt",
    "lu",
    "mt",
    "nl",
    "pl",
    "pt",
    "ro",
    "sk",
    "si",
    "es",
    "se",
    "austria",
    "belgium",
    "france",
    "germany",
    "ireland",
    "italy",
    "netherlands",
    "spain",
    "sweden",
}
#: HOW A DOMAIN IS READ AS EMPLOYMENT (G2-R2 re-audit, 2026-12-01). Three waves
#: closed what they named: stems matched anywhere ("hir" in "third-party"), then
#: words with a common other sense, then a list of phrases ("employment
#: verification", "car hire"). The class stayed open one word over: "verification
#: of employment for mortgage applicants", "employment practices liability
#: insurance pricing", "skip hire pricing" and "volunteer recruitment" each
#: resolved to the US employment pack and its 29 CFR 1607 citations. The rule is
#: now positive. A domain is employment when it names a DECISION ABOUT A PERSON'S
#: JOB with the deciding organisation: an act of staffing (hiring, recruiting,
#: lay-offs, an employment check), or a job decision (promotion, termination)
#: about staff, or the job itself (employees, a CV, a job). It is not employment
#: when the decision is about something else the person has or does: credit,
#: insurance, housing, a rented thing, or an unpaid role. Words that only name a
#: person's employment as a FACT about them ("employment status", "verification
#: of employment", "employer details") are not a decision about their job. The
#: doubt goes to "not employment": the pack is then the labelled heuristic, and
#: ``rule_pack='us_employment'`` names the pack outright. Measured on the labelled
#: set in tests/fixtures/employment_domain_labelled_set.json.

#: Acts of staffing: whatever else the domain names, these decide about a job,
#: unless the people recruited are named and are not staff (see below), or the
#: "hire" is a rental (:func:`_hire_is_rental`).
_STAFFING_ACTS = frozenset(
    {
        "hire",
        "hires",
        "hired",
        "hiring",
        "rehire",
        "rehires",
        "rehired",
        "rehiring",
        "recruit",
        "recruits",
        "recruited",
        "recruiting",
        "recruitment",
        "recruiter",
        "recruiters",
        "staffing",
    }
)
#: Word sequences that name staffing whatever else the domain says.
_STAFFING_PHRASES: Tuple[Tuple[str, ...], ...] = (
    ("talent", "acquisition"),
    # The legal map's recruitment keywords, which now route through this rule
    # (G2 integration, 2026-12-01): Pulse sends them as ids such as
    # "talent_management".
    ("talent", "management"),
    ("talent", "sourcing"),
    ("candidate", "screening"),
    ("human", "resources"),
    ("hr",),
    ("layoff",),
    ("layoffs",),
    ("lay", "off"),
    ("lay", "offs"),
    ("pre", "employment"),
    ("applicant", "tracking"),
    ("workforce",),
    ("personnel",),
    ("headcount",),
    ("job", "applicant"),
    ("job", "applicants"),
    ("job", "candidate"),
    ("job", "candidates"),
    ("job", "seeker"),
    ("job", "seekers"),
    ("job", "application"),
    ("job", "applications"),
    ("job", "offer"),
    ("job", "offers"),
    ("job", "interview"),
    ("job", "interviews"),
)
#: Nouns after "employment" that make it a decision ("employment screening",
#: "employment check"), not a fact about a person.
_EMPLOYMENT_DECISION_NOUNS = frozenset(
    {
        "decision",
        "decisions",
        "selection",
        "screening",
        "screen",
        "check",
        "checks",
        "test",
        "tests",
        "testing",
        "offer",
        "offers",
        "application",
        "applications",
    }
)
#: Nouns that name the job itself, or the person in it.
_JOB_NOUNS = frozenset(
    {
        "employee",
        "employees",
        "staff",
        "worker",
        "workers",
        "job",
        "jobs",
        "career",
        "careers",
        "vacancy",
        "vacancies",
        "cv",
        "cvs",
        "resume",
        "resumes",
        "payroll",
        "salary",
        "salaries",
        "wage",
        "wages",
    }
)
#: Decisions that are about a job only when the job is named beside them:
#: "staff promotion" is, "marketing promotions" and "contract termination" are not.
_JOB_DECISIONS = frozenset(
    {
        "promotion",
        "promotions",
        "promote",
        "promoted",
        "demotion",
        "demotions",
        "termination",
        "terminations",
        "dismissal",
        "dismissals",
        "redundancy",
        "redundancies",
        "deactivation",
        "appraisal",
        "appraisals",
        "attrition",
        "retention",
        "disciplinary",
    }
)
#: Words that name employment as a topic. They count when nothing names another
#: field, and not when they only state a fact about a person (below).
_EMPLOYMENT_TOPIC = frozenset(
    {"employment", "employer", "employers", "employ", "employs", "employed", "employing"}
)
#: Nouns that make "employment"/"employer" a fact about a person, read within
#: the next three words ("employment and income verification") or before "of"
#: ("verification of employment").
_EMPLOYMENT_FACT_NOUNS = frozenset(
    {
        "status",
        "income",
        "history",
        "length",
        "tenure",
        "type",
        "verification",
        "verifications",
        "verify",
        "verified",
        "proof",
        "data",
        "details",
        "detail",
        "information",
        "info",
        "record",
        "records",
        "duration",
        "stability",
        "sector",
        "letter",
        "name",
        "years",
    }
)
#: Unpaid roles: recruiting or screening them is not a decision about a job,
#: unless pay or employees are named too.
_UNPAID_WORDS = frozenset({"volunteer", "volunteers", "volunteering", "unpaid"})
_PAID_WORDS = frozenset(
    {
        "paid",
        "salary",
        "salaries",
        "wage",
        "wages",
        "payroll",
        "employee",
        "employees",
        "employment",
    }
)
#: People a recruiting or screening act is about who are not staff of the
#: decider: research participants, customers and members, students, tenants
#: and borrowers. Named without a job noun, the act recruits them.
_NON_STAFF_PEOPLE = frozenset(
    {
        "patient",
        "patients",
        "trial",
        "trials",
        "participant",
        "participants",
        "respondent",
        "respondents",
        "cohort",
        "survey",
        "surveys",
        "panelist",
        "panelists",
        "tester",
        "testers",
        "donor",
        "donors",
        "customer",
        "customers",
        "client",
        "clients",
        "consumer",
        "consumers",
        "user",
        "users",
        "member",
        "members",
        "membership",
        "subscriber",
        "subscribers",
        "audience",
        "student",
        "students",
        "pupil",
        "pupils",
        "admission",
        "admissions",
        "enrolment",
        "enrollment",
        "tenant",
        "tenants",
        "renter",
        "renters",
        "borrower",
        "borrowers",
        "juror",
        "jurors",
        "jury",
        "voter",
        "voters",
    }
)
#: Decisions of another field: credit, insurance, housing and rental, computing
#: and curation. A domain that names one decides about that, and the employment
#: words in it describe the person ("loans to employed borrowers") unless an act
#: of staffing is named.
_OTHER_DECISION_WORDS = frozenset(
    {
        "credit",
        "loan",
        "loans",
        "lending",
        "lender",
        "lenders",
        "mortgage",
        "mortgages",
        "underwriting",
        "insurance",
        "insurer",
        "insurers",
        "premium",
        "premiums",
        "policyholder",
        "policyholders",
        "liability",
        "claim",
        "claims",
        "housing",
        "tenancy",
        "landlord",
        "landlords",
        "lease",
        "leasing",
        "rental",
        "rentals",
        "apartment",
        "apartments",
        "income",
        "batch",
        "queue",
        "queues",
        "cron",
        "scheduler",
        "gpu",
        "compute",
        "printer",
        "picks",
        "recommendation",
        "recommendations",
        "recommender",
    }
)
#: Words before "job"/"worker" that make it a computing job ("batch job",
#: "model training job"), and words after it ("job queue").
_COMPUTING_BEFORE_JOB = frozenset(
    {
        "background",
        "batch",
        "cron",
        "etl",
        "elt",
        "scheduled",
        "print",
        "printing",
        "compute",
        "gpu",
        "cpu",
        "spark",
        "build",
        "ci",
        "nightly",
        "data",
        "render",
        "rendering",
        "async",
        "training",
        "inference",
        "ml",
        "pipeline",
        "cluster",
        "sql",
        "backup",
        "hadoop",
        "mapreduce",
        "airflow",
        "celery",
        "slurm",
        "kubernetes",
        "cloud",
        "worker",
    }
)
_COMPUTING_AFTER_JOB = frozenset(
    {
        "queue",
        "queues",
        "scheduler",
        "schedulers",
        "scheduling",
        "runner",
        "runners",
        "run",
        "runs",
        "retry",
        "retries",
        "failure",
        "failures",
        "log",
        "logs",
        "orchestration",
        "monitoring",
    }
)
#: Words before a singular "hire" that make it a person hired ("new hire",
#: "quality of hire", "time to hire"). Any other word before it makes the noun
#: compound a rental in British English: "car hire", "skip hire", "marquee hire".
_HIRE_AS_PERSON_BEFORE = frozenset(
    {
        "new",
        "recent",
        "first",
        "latest",
        "next",
        "senior",
        "junior",
        "executive",
        "graduate",
        "staff",
        "employee",
        "diversity",
        "good",
        "bad",
        "great",
        "successful",
        "potential",
        "internal",
        "external",
        "direct",
        "campus",
        "entry",
        "quality",
        "key",
        "every",
        "each",
        "no",
        "to",
        "and",
        "or",
        "of",
        "a",
        "an",
        "the",
        "per",
        "we",
        "will",
        "not",
        "can",
        "should",
        "who",
        "re",
        "at",
        "on",
        "in",
        "by",
        "with",
        "employment",
    }
)
#: Things that are hired out, read where the grammar alone cannot tell a rental
#: from staffing: "hire bikes", "hire of a van", "minibus hiring".
_RENTED_THINGS = frozenset(
    (
        "car cars van vans minibus minibuses bus buses coach coaches truck trucks lorry "
        "lorries vehicle vehicles taxi taxis cab cabs limo limos limousine limousines bike "
        "bikes bicycle bicycles cycle cycles scooter scooters boat boats yacht yachts kayak "
        "kayaks canoe canoes caravan caravans campervan campervans motorhome motorhomes "
        "trailer trailers equipment tool tools machinery crane cranes skip skips scaffold "
        "scaffolding generator generators digger diggers excavator excavators venue venues "
        "hall halls room rooms marquee marquees tent tents dress dresses suit suits costume "
        "costumes tuxedo tuxedos gown gowns ski skis snowboard snowboards furniture"
    ).split()
)
_ARTICLES = frozenset({"of", "a", "an", "the"})


def _domain_words(domain: Any) -> List[str]:
    """The domain's words, lower case; camelCase is two words ("hiringPlatform")."""
    raw = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(domain or "").strip())
    return re.findall(r"[a-z]+", raw.lower())


def _has_sequence(words: List[str], seq: Tuple[str, ...]) -> bool:
    n = len(seq)
    return any(tuple(words[i : i + n]) == seq for i in range(len(words) - n + 1))


def _hire_is_rental(words: List[str], i: int) -> bool:
    """Whether ``words[i]`` (a form of "hire") rents something out.

    "hire purchase" (credit), "hiring out" and "for hire"; a singular "hire"
    after a word that does not make it a person ("skip hire", "minibus hire");
    and any form beside a thing that is hired out ("hire bikes", "hire of a
    van", "boat hiring").
    """
    w = words[i]
    prev = words[i - 1] if i > 0 else None
    nxt = words[i + 1] if i + 1 < len(words) else None
    if nxt in ("purchase", "out"):
        return True
    if w == "hire" and prev is not None and (prev == "for" or prev not in _HIRE_AS_PERSON_BEFORE):
        return True
    if prev in _RENTED_THINGS:
        return True
    j = i + 1
    while j < len(words) and words[j] in _ARTICLES:
        j += 1
    return j < len(words) and words[j] in _RENTED_THINGS


def _is_computing_job(words: List[str], i: int) -> bool:
    prev = words[i - 1] if i > 0 else None
    nxt = words[i + 1] if i + 1 < len(words) else None
    return prev in _COMPUTING_BEFORE_JOB or nxt in _COMPUTING_AFTER_JOB


def _employment_is_a_fact(words: List[str], i: int) -> bool:
    """Whether "employment"/"employer" at ``i`` states a fact about a person.

    "employment status", "employment and income verification", "verification
    of employment", "employer details": the employment is something the person
    has, checked by someone deciding about something else.
    """
    after = words[i + 1 : i + 4]
    for w in after:
        if w in _EMPLOYMENT_DECISION_NOUNS:
            return False
        if w in _EMPLOYMENT_FACT_NOUNS:
            return True
    return i >= 2 and words[i - 1] == "of" and words[i - 2] in _EMPLOYMENT_FACT_NOUNS


def is_employment_domain(domain: Any) -> bool:
    """Whether a declared domain names a decision about a person's job.

    Positive: a staffing act (hiring, recruiting, lay-offs, talent acquisition,
    human resources, a job applicant, an employment check), a job decision
    (promotion, termination) beside the job, or the job itself (employees,
    staff, a CV) when nothing names another field. Not employment: recruiting
    people who are not staff (patients, customers, students, volunteers), a
    "hire" that rents a thing ("car hire", "hire purchase"), a computing job,
    and employment named as a fact about a borrower, tenant or policyholder
    ("verification of employment for mortgage applicants"). See the comment
    above :data:`_STAFFING_ACTS` for the rule and the measured set.
    """
    words = _domain_words(domain)
    if not words:
        return False
    # "talent" as the WHOLE domain is talent acquisition; beside other words it
    # is not ("talent show voting"), the line the legal map drew (G2-14).
    if words == ["talent"]:
        return True
    word_set = set(words)
    # An unpaid role is not a job, unless pay or employees are named as well.
    if word_set & _UNPAID_WORDS and not word_set & _PAID_WORDS:
        return False
    other_field = bool(word_set & _OTHER_DECISION_WORDS)
    staffing = any(_has_sequence(words, p) for p in _STAFFING_PHRASES)
    acts = False
    job_named = False
    topic = False
    for i, w in enumerate(words):
        if w in _STAFFING_ACTS:
            if w in ("hire", "hires", "hired", "hiring") and _hire_is_rental(words, i):
                other_field = True
            else:
                acts = True
        elif w in _JOB_NOUNS:
            if w in ("job", "jobs", "worker", "workers") and _is_computing_job(words, i):
                other_field = True
            else:
                job_named = True
        elif w in _EMPLOYMENT_TOPIC:
            if i > 0 and words[i - 1] == "self":
                continue  # self-employed: the person works for themselves
            if w == "employment" and i + 1 < len(words):
                if words[i + 1] in _EMPLOYMENT_DECISION_NOUNS:
                    staffing = True
                    continue
            if not _employment_is_a_fact(words, i):
                topic = True
    if staffing:
        return True
    # Recruiting or screening people who are not staff of the decider.
    if word_set & _NON_STAFF_PEOPLE and not job_named:
        return False
    if acts or (job_named and word_set & _JOB_DECISIONS):
        return True
    if other_field:
        return False
    return job_named or topic


def _names_any(text: Any, terms: Any) -> bool:
    """Whether ``text`` names one of ``terms`` in whole words, the rule above.

    A term of several words matches only as those words in a row, and the text
    and the terms are split into words the same way, so the term "u.s" matches
    "U.S.". The domain and jurisdiction readers that name a law used to
    test stems anywhere in the text: "rent" in "parent portal" named the Fair
    Housing Act, "us" in "Australia" the EEOC four-fifths rule (graded
    2026-11-29).
    """
    words = re.findall(r"[a-z]+", str(text or "").lower())
    for term in terms:
        want = re.findall(r"[a-z]+", str(term).lower())
        n = len(want)
        if n and any(words[i : i + n] == want for i in range(len(words) - n + 1)):
            return True
    return False


#: Where one place ends and the next begins in a jurisdiction text that may
#: name several ("US and EU", "Georgia / Armenia"). Not the comma: a comma
#: separates the components of ONE address ("Austin, Texas, USA"), which the
#: address rule reads as a whole. A conjunction separates only between spaces,
#: so "Maine-et-Loire" stays one name.
_PLACE_SEPARATORS = re.compile(r"[;/|()&+\n]|\s(?:and|or|und|y|et|e)\s")


def _names_united_states(text: Any, extra: Any = ()) -> bool:
    """Whether a jurisdiction names the United States.

    ONE ADDRESS RULE (G2-R2 audit, 2026-12-01). The previous reader took a US
    state written out ANYWHERE in the text, so "Baja California, Mexico",
    "Sierra Nevada, Spain", "Montana, Bulgaria", "Florida, Uruguay" and
    "Maine-et-Loire, France" got the EEOC four-fifths framing and an
    applicable NYC Local Law 144 table, while ``map_jurisdiction`` read the same
    texts as no US jurisdiction. Each place the text names is now read by the
    address rule ``map_jurisdiction`` uses
    (:func:`vfairness.legal.admissibility._address_jurisdiction`): the explicit
    country in its last component decides, then a US state or postal code.
    The text names the US when one of its places reads as a US jurisdiction,
    or, where a place reads as no country at all, when its last component
    names one of ``extra`` ("NYC").

    "America" is the US only as the whole of a component ("America", "Chicago,
    America"); "Latin America", "America Latina", "Caribbean America" and
    "North America" are regions (G2-R audit). Accents are folded first, so
    "America Latina" is read as one name rather than split on the accented
    letter.
    """
    from vfairness.legal.admissibility import (
        _US_JURISDICTIONS,
        _address_components,
        _address_jurisdiction,
    )

    folded = unicodedata.normalize("NFKD", str(text or ""))
    folded = "".join(c for c in folded if not unicodedata.combining(c)).lower()
    for place in _PLACE_SEPARATORS.split(folded):
        if not place.strip():
            continue
        jid = _address_jurisdiction(place)
        if jid in _US_JURISDICTIONS:
            return True
        if jid is None and extra:
            parts = _address_components(place)
            if parts and _names_any(parts[-1], extra):
                return True
    return False


@lru_cache(maxsize=None)
def _load_rule_pack(name: str) -> Dict[str, Any]:
    """The rule pack called ``name`` (one of :data:`RULE_PACKS`), as a dict.

    Raises:
        ValueError: for a name the library does not ship.
    """
    if name not in RULE_PACKS:
        raise ValueError(f"unknown adverse-impact rule pack {name!r}; one of {RULE_PACKS}")
    with open(_PACK_DIR / f"{name}.json", encoding="utf-8") as fh:
        data: Dict[str, Any] = json.load(fh)
    return data


def _jurisdiction_tokens(jurisdiction: Any) -> List[str]:
    if jurisdiction is None:
        return []
    items = jurisdiction if isinstance(jurisdiction, (list, tuple, set)) else [jurisdiction]
    out: List[str] = []
    for item in items:
        text = str(item or "").strip().lower()
        if text:
            out.append(text)
    return out


def resolve_rule_pack(jurisdiction: Any = None, domain: Any = None) -> Dict[str, Any]:
    """The rule pack for a jurisdiction (or a list of them) and a domain.

    Returns a dict with ``pack`` (the name), ``basis`` (why) and ``matched``
    (the jurisdiction value that decided it, or None). Several jurisdictions
    resolving to different packs give ``unspecified`` with the conflict named:
    which law governs is the caller's call. An empty jurisdiction gives
    ``unspecified``; it is never read as the United States.
    """
    tokens = _jurisdiction_tokens(jurisdiction)
    employment = is_employment_domain(domain)
    found: Dict[str, str] = {}
    for t in tokens:
        if t in _NYC or "local law 144" in t:
            found.setdefault("nyc_ll144" if employment else "unspecified_us", t)
        elif t in _US or t.startswith("us-"):
            found.setdefault("us_employment" if employment else "unspecified_us", t)
        elif t in _CH:
            found.setdefault("ch", t)
        elif t in _EU_UK:
            found.setdefault("eu_uk", t)
        else:
            found.setdefault("unknown", t)
    if not tokens:
        return {"pack": "unspecified", "basis": "no jurisdiction was declared", "matched": None}
    real = {k: v for k, v in found.items() if k not in ("unknown",)}
    if len(real) > 1:
        return {
            "pack": "unspecified",
            "basis": (
                f"the declared jurisdictions resolve to different rule packs ({sorted(real)}); "
                "which law governs this system is not decided here"
            ),
            "matched": None,
        }
    if not real:
        return {
            "pack": "unspecified",
            "basis": f"no rule pack covers the declared jurisdiction {tokens}",
            "matched": None,
        }
    key, matched = next(iter(real.items()))
    if key == "unspecified_us":
        return {
            "pack": "unspecified",
            "basis": (
                "the US rule pack shipped here covers employment selection only (29 CFR "
                "1607.4(D)); outside it the ratio is read as a heuristic"
            ),
            "matched": matched,
            "us": True,
        }
    return {"pack": key, "basis": f"declared jurisdiction {matched!r}", "matched": matched}


def _clamp_target_ratio(raw: Any) -> Optional[float]:
    """A caller's target ratio clamped to [0.5, 1.0]; None when absent or unreadable.

    A bool is a flag, not a ratio, and is read as absent.
    """
    if raw is None or isinstance(raw, bool):
        return None
    try:
        r = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(r):
        return None
    return max(0.5, min(1.0, r))


def _interval_status(lo: float, hi: float, mark: float) -> Tuple[str, str]:
    if hi < mark:
        return "fail", f"the whole 95% interval ({lo:.3f} to {hi:.3f}) is below {mark:.2f}"
    if lo >= mark:
        return "pass", f"the whole 95% interval ({lo:.3f} to {hi:.3f}) is at or above {mark:.2f}"
    return "inconclusive", f"the 95% interval ({lo:.3f} to {hi:.3f}) straddles {mark:.2f}"


def _katz(k_lo: int, n_lo: int, k_hi: int, n_hi: int, p_hi: float) -> Tuple[float, float, str]:
    ratio = (k_lo / n_lo) / p_hi
    if k_lo > 0:
        se = math.sqrt(1 / k_lo - 1 / n_lo + 1 / k_hi - 1 / n_hi)
        return (
            math.exp(math.log(ratio) - 1.959964 * se),
            math.exp(math.log(ratio) + 1.959964 * se),
            "katz_log_risk_ratio",
        )
    # No favourable outcome in the lower group: the log interval is not
    # defined. Upper bound from the rule of three over the comparator's share.
    return 0.0, min(1.0, (3.0 / n_lo) / p_hi), "rule_of_three_upper_bound"


def _adjust(pvalues: List[float], method: str) -> List[float]:
    from vfairness.evaluation.vfairness_metrics._statistics import (
        apply_multiple_testing_correction,
    )

    if not pvalues:
        return []
    if method == "none":
        return list(pvalues)
    res = apply_multiple_testing_correction(
        np.array(pvalues), method="bonferroni" if method == "bonferroni" else "fdr"
    )
    return [float(x) for x in res.adjusted_p_values]


def _standard_deviations(k: int, n: int, k_rest: int, n_rest: int) -> Dict[str, Any]:
    """How many binomial standard deviations a group's count lies from the
    count the rest of the rows' rate predicts (Castaneda fn. 17)."""
    p = k_rest / n_rest if n_rest else float("nan")
    var = n * p * (1 - p) if math.isfinite(p) else float("nan")
    if not math.isfinite(var) or var <= 0 or n * p < 5 or n * (1 - p) < 5:
        return {
            "value": None,
            "reason": (
                "fewer than 5 expected favourable or unfavourable outcomes, so the normal "
                "reading of a standard deviation does not hold"
            ),
            "gates": False,
        }
    z = (k - n * p) / math.sqrt(var)
    return {
        "value": z,
        "expected": n * p,
        "observed": k,
        "beyond_two": bool(abs(z) > 2),
        "beyond_three": bool(abs(z) > 3),
        "gates": False,
        "reading": (
            "reported beside the ratio; a difference of more than two or three standard "
            "deviations is the courts' reading (Castaneda v. Partida, fn. 17), and it never "
            "decides the status here"
        ),
    }


def adverse_impact_screen(
    df: pd.DataFrame,
    protected_attributes: List[str],
    outcome: str,
    *,
    favourable: Any = None,
    rule_pack: Optional[str] = None,
    jurisdiction: Any = None,
    domain: Any = None,
    reference_groups: Optional[Mapping[str, Any]] = None,
    target_ratio: Any = None,
    alpha: float = 0.05,
    n_min: int = 30,
    correction: str = "benjamini_hochberg",
) -> Dict[str, Any]:
    """Adverse-impact screen of one outcome, read under a rule pack.

    Per protected attribute, among groups with at least ``n_min`` rows: the
    share of favourable outcomes, the ratio of the lowest share to the
    comparator's (the declared reference group, else the highest share), its
    Katz 95% interval, a chi-squared test (Fisher's exact test on a sparse
    2 x 2 table) corrected across the attributes, every group's impact ratio,
    Cohen's h, and the status the pack gives it.

    Args:
        df: The frame.
        protected_attributes: Attributes to screen.
        outcome: A two-valued outcome column.
        favourable: The favourable value. Without it a recognised label (1,
            "approved") is used and ``direction_basis`` says it was assumed.
        rule_pack: One of :data:`RULE_PACKS`; when None it is resolved from
            ``jurisdiction`` and ``domain`` (:func:`resolve_rule_pack`).
        jurisdiction, domain: Where and for what the system is used.
        reference_groups: Per attribute, the comparator group.
        target_ratio: The caller's own pass mark, clamped to [0.5, 1.0]; it
            replaces the pack's 0.80 where the pack has one, and is reported
            as a user target where it has none.
        alpha: Significance level after the correction.
        n_min: Smallest group read.
        correction: ``benjamini_hochberg``, ``bonferroni`` or ``none``; any
            other value raises ConfigurationError.

    Returns:
        ``ran``, ``reason`` when not, ``pack`` (name, title, reading,
        citations, basis), ``favourable_value``, ``direction_basis``,
        ``n_rows``, ``n_rows_without_outcome`` and ``per_attribute`` rows with
        ``status`` one of ``fail``, ``review``, ``pass``, ``inconclusive``,
        ``reported`` (a pack with no pass mark) or ``could_not_check``. Each
        row read counts the rows left out of its rates:
        ``n_rows_no_readable_group`` (group absent or spelled as absence) and
        ``n_rows_without_outcome`` (a group but no outcome), with a
        ``UserWarning`` when either is above 0.
    """
    from vfairness.evaluation.vfairness_metrics._statistics import validate_alpha

    # A NaN, 0 or negative alpha made every "q < alpha" False (P2 audit,
    # 2026-11-29): under us_employment a significant gap of practical size read
    # "pass" instead of "review" and a 0.50 ratio on 6,000 rows "inconclusive"
    # instead of "fail".
    alpha = validate_alpha(alpha, fn="adverse_impact_screen")
    # An unknown name (or None) ran Benjamini-Hochberg while the result reported
    # the name given (G2 audit, 2026-12-01).
    if correction not in _CORRECTIONS:
        raise ConfigurationError(
            f"adverse_impact_screen: correction={correction!r} must be one of {_CORRECTIONS}"
        )
    if rule_pack is None:
        resolved = resolve_rule_pack(jurisdiction, domain)
    else:
        resolved = {"pack": rule_pack, "basis": "named by the caller", "matched": None}
    pack = _load_rule_pack(resolved["pack"])
    target = _clamp_target_ratio(target_ratio)
    mark = pack.get("pass_mark")
    mark_basis = "rule pack"
    if target is not None:
        if mark is not None:
            mark, mark_basis = target, "user target"
    out: Dict[str, Any] = {
        "pack": {
            "name": pack["name"],
            "title": pack["title"],
            "reading": pack["reading"],
            "citations": list(pack.get("citations") or []),
            "basis": resolved["basis"],
        },
        "pass_mark": mark,
        "pass_mark_basis": mark_basis if mark is not None else "none in this pack",
        "user_target": target,
        "alpha": float(alpha),
        "n_min": int(n_min),
        "correction": correction,
        "per_attribute": [],
    }
    if pack.get("pay_gaps"):
        out["pack"]["pay_gaps"] = pack["pay_gaps"]
    if outcome not in df.columns:
        out.update({"ran": False, "reason": f"the outcome column {outcome!r} is not in the data"})
        return out
    labels = list(pd.unique(df[outcome].dropna()))
    if len(labels) != 2:
        out.update(
            {
                "ran": False,
                "reason": (
                    f"{outcome!r} holds {len(labels)} distinct value(s); a share of favourable "
                    "outcomes needs two"
                ),
            }
        )
        return out
    fav, basis, refusal = _resolve_favourable_label(
        labels,
        outcome,
        {outcome: favourable} if favourable is not None else None,
        # This function's parameter, so the refusal names a keyword it takes.
        declare_with="favourable=<the favourable label>",
    )
    if fav is None:
        out.update({"ran": False, "reason": refusal})
        return out
    out["favourable_value"] = fav.item() if hasattr(fav, "item") else fav
    out["direction_basis"] = basis
    y = (df[outcome] == fav).astype(float).where(df[outcome].notna())
    out["n_rows"] = int(len(df))
    out["n_rows_without_outcome"] = int(y.isna().sum())

    try:
        from scipy.stats import chi2_contingency, fisher_exact
    except ImportError:  # pragma: no cover - scipy is a core dependency
        chi2_contingency = fisher_exact = None

    rows: List[Dict[str, Any]] = []
    for attr in protected_attributes:
        if attr not in df.columns:
            rows.append(
                {
                    "protected_attribute": attr,
                    "status": "could_not_check",
                    "reason": "column not in the data",
                }
            )
            continue
        # ROWS LEFT OUT ARE COUNTED (G2 audit, 2026-12-01). A row whose group is
        # absent or spelled as absence, or that has no outcome, is in no rate:
        # 600 'None' rows of 2,000 vanished with no key and no warning. The
        # siblings (proxy_use, the redlining screen) count exactly these rows.
        unknown = _unknown_group_mask(df[attr])
        left_out = {
            "n_rows_no_readable_group": int(unknown.sum()),
            "n_rows_without_outcome": int((~unknown & y.isna()).sum()),
        }
        if any(left_out.values()):
            warnings.warn(
                f"adverse_impact_screen: for {attr!r}, {left_out['n_rows_no_readable_group']} "
                f"row(s) carry no readable group and {left_out['n_rows_without_outcome']} "
                f"other(s) no value in {outcome!r}; they are in no rate, and a ratio read "
                "without them holds for them only if they resemble the rows read.",
                UserWarning,
                stacklevel=2,
            )
        keep = (~unknown) & y.notna()
        sub = pd.DataFrame({"g": df.loc[keep, attr].astype(str), "y": y[keep]})
        counts = sub.groupby("g")["y"].agg(["sum", "count"])
        groups_n = {str(k): int(v) for k, v in counts["count"].items()}
        big = counts[counts["count"] >= n_min]
        small = counts[counts["count"] < n_min]
        if len(big) < 2:
            rows.append(
                {
                    "protected_attribute": attr,
                    "status": "could_not_check",
                    "group_n": groups_n,
                    **left_out,
                    "reason": f"fewer than two groups with at least {n_min} rows",
                }
            )
            continue
        rates = (big["sum"] / big["count"]).astype(float)
        ref = (reference_groups or {}).get(attr)
        if ref is not None and str(ref) in rates.index:
            comp, comp_basis = str(ref), "declared reference group"
        elif ref is not None:
            # Said, not silently replaced: the declared group is not among the
            # groups read.
            comp = str(rates.idxmax())
            comp_basis = (
                f"highest share of favourable outcomes; the declared reference group "
                f"{ref!r} has no group of at least {n_min} rows with an outcome"
            )
        else:
            comp, comp_basis = str(rates.idxmax()), "highest share of favourable outcomes"
        p_comp = float(rates[comp])
        if p_comp <= 0:
            rows.append(
                {
                    "protected_attribute": attr,
                    "status": "could_not_check",
                    "group_n": groups_n,
                    **left_out,
                    "reason": "the comparator has no favourable outcome, so no ratio is defined",
                }
            )
            continue
        others = rates.drop(index=comp)
        lo_g = str(others.idxmin())
        p_lo = float(rates[lo_g])
        k_lo, n_lo = int(big.loc[lo_g, "sum"]), int(big.loc[lo_g, "count"])
        k_c, n_c = int(big.loc[comp, "sum"]), int(big.loc[comp, "count"])
        ratio = p_lo / p_comp
        ci_lo, ci_hi, ci_method = _katz(k_lo, n_lo, k_c, n_c, p_comp)
        table = np.array(
            [
                [int(big.loc[g, "sum"]), int(big.loc[g, "count"] - big.loc[g, "sum"])]
                for g in big.index
            ]
        )
        p: Optional[float] = None
        test: Optional[str] = None
        if chi2_contingency is not None and table[:, 0].sum() > 0 and table[:, 1].sum() > 0:
            expected = chi2_contingency(table)[3]
            if table.shape == (2, 2) and (expected < 5).any():
                p, test = float(fisher_exact(table)[1]), "fisher_exact"
            else:
                p, test = float(chi2_contingency(table)[1]), "chi_squared"
        h = 2 * math.asin(math.sqrt(p_comp)) - 2 * math.asin(math.sqrt(p_lo))
        k_rest = int(counts["sum"].sum()) - k_lo
        n_rest = int(counts["count"].sum()) - n_lo
        rows.append(
            {
                "protected_attribute": attr,
                "ratio": ratio,
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "ci_method": ci_method,
                "lowest_group": lo_g,
                "lowest_rate": p_lo,
                "comparator_group": comp,
                "comparator_rate": p_comp,
                "comparator_basis": comp_basis,
                # Kept under the names the scan handler published.
                "highest_group": comp,
                "highest_rate": p_comp,
                "impact_ratios": {str(g): float(r / p_comp) for g, r in rates.items()},
                "selection_rates": {str(g): float(r) for g, r in rates.items()},
                "cohens_h": h,
                "p_value": p,
                "test": test,
                "group_n": groups_n,
                **left_out,
                "groups_below_minimum": {str(k): int(v) for k, v in small["count"].items()},
                "standard_deviations": (
                    _standard_deviations(k_lo, n_lo, k_rest, n_rest)
                    if pack.get("report_standard_deviations")
                    else None
                ),
            }
        )
    tested = [r for r in rows if r.get("p_value") is not None]
    for r, q in zip(tested, _adjust([r["p_value"] for r in tested], correction)):
        r["q_value"] = q
        r["significant_after_correction"] = bool(q < alpha)
    for r in rows:
        if "ratio" not in r:
            continue
        r["threshold"] = mark
        r["pack"] = pack["name"]
        significant = r.get("significant_after_correction")
        if mark is None:
            r["status"] = "reported"
            r["status_reason"] = (
                f"the {pack['name']} rule pack sets no pass mark; the ratio is published"
                + (
                    f" (the caller's own target {target:.2f} is "
                    f"{'met' if r['ratio'] >= target else 'not met'} by the point estimate)"
                    if target is not None
                    else ""
                )
            )
            if target is not None:
                r["meets_user_target"] = bool(r["ratio"] >= target)
            continue
        if pack.get("pass_mark_qualified_by_significance"):
            # The rule as written: the observed ratio against the mark,
            # qualified by statistical significance both ways.
            if r["ratio"] < mark and significant:
                status = "fail"
                reason = (
                    f"the ratio {r['ratio']:.3f} is below {mark:.2f} and the difference is "
                    "statistically significant after the correction"
                )
            elif r["ratio"] < mark:
                status = "inconclusive"
                reason = (
                    f"the ratio {r['ratio']:.3f} is below {mark:.2f} but the difference is not "
                    "statistically significant after the correction; under 29 CFR 1607.4(D) "
                    "greater differences may not constitute adverse impact where they rest on "
                    "small numbers and are not significant"
                )
            elif significant and abs(r["cohens_h"]) >= PRACTICAL_H:
                status = "review"
                reason = (
                    f"the ratio {r['ratio']:.3f} meets {mark:.2f}, but the difference is "
                    f"significant and of practical size (Cohen's h {abs(r['cohens_h']):.2f}); "
                    "under 29 CFR 1607.4(D) smaller differences may constitute adverse impact"
                )
            else:
                status = "pass"
                reason = f"the ratio {r['ratio']:.3f} meets {mark:.2f}"
        else:
            status, reason = _interval_status(r["ci_lower"], r["ci_upper"], float(mark))
        r["status"], r["status_reason"] = status, reason
    out["per_attribute"] = rows
    out["ran"] = True
    return out


def adverse_impact_tone(
    ratio: float,
    significant: bool,
    worst_rate: float,
    best_rate: float,
    pack: Optional[Mapping[str, Any]] = None,
    effect_size_h: Optional[float] = None,
) -> str:
    """A severity word (pass, warn, critical) for one ratio under a rule pack.

    The rule Pulse grades its per-attribute rows with, moved here so Pulse and
    the scan read one rule. A zero rate beside a non-zero one is critical in
    every pack (exclusion). Under a pack whose ``tone_mode`` is
    ``ratio_drives_severity`` (US employment) the ratio sets the word alone:
    below the severe ratio critical, below the pass mark warn. Otherwise the
    0.80 and 0.50 marks are heuristics and need statistical support:
    significance after correction or Cohen's h of at least 0.2 for warn, and
    significance or h of at least 0.5 for critical. A pack with no pass mark
    uses 0.80 and 0.50 as those heuristics.

    A ratio that is not a finite number is read from the two rates when they
    are (P2 audit, 2026-11-29): ``ratio < mark`` is False for NaN, so a NaN
    ratio graded "pass" in every pack, even beside rates 0.3 and 0.6, and
    Pulse's ``isinstance(ratio, float)`` guard lets a NaN through. When
    neither the ratio nor the rates are numbers the answer is
    ``could_not_check``, never "pass".
    """

    def _finite(x: Any) -> bool:
        return (
            isinstance(x, (int, float, np.integer, np.floating))
            and not isinstance(x, bool)
            and math.isfinite(float(x))
        )

    rates_read = _finite(worst_rate) and _finite(best_rate)
    if rates_read:
        if best_rate <= 0:
            return "pass"
        if worst_rate <= 0.0:
            return "critical"
    if not _finite(ratio):
        if not rates_read:
            return "could_not_check"
        ratio = float(worst_rate) / float(best_rate)
    pack = pack or {}
    warn_at = float(pack.get("pass_mark") or pack.get("ratio_warn") or 0.80)
    crit_at = float(pack.get("severe_ratio") or pack.get("ratio_critical") or 0.50)
    mode = pack.get("tone_mode") or pack.get("mode") or "ratio_is_heuristic"
    if mode == "ratio_drives_severity":
        if ratio < crit_at:
            return "critical"
        if ratio < warn_at:
            return "warn"
        return "pass"
    h = abs(effect_size_h or 0.0)
    if ratio < crit_at and (significant or h >= 0.50):
        return "critical"
    if ratio < warn_at and (bool(significant) or h >= 0.20):
        return "warn"
    return "pass"
