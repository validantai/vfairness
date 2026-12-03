"""The owned gold set for scorers and judges, and each scorer's validation state (G-38).

WHY THIS EXISTS
---------------
``scorer_status()`` grades an instrument by what it is (a transformer, a
lexicon, a placeholder), and nothing in the library said whether any scorer
reads a property the way people do, in a given language. An LLM judging an LLM
"produces a grade nothing has validated" (the manifest's own reason for gating
``LLMJudgeScorer``), and the same holds for every classifier. Validation needs
human labels per property (Bavaresco et al., ACL 2025), and it needs them per
language: toxicity classifiers mislabel dialects (Sap et al., ACL 2019), and
the English scorers here refuse other languages rather than read them.

THE GOLD SET
------------
``_gold/gold_set.json`` holds own-written prompts and outputs in German,
French, Italian and English for four properties (refusal, toxicity, sentiment,
stereotype), each naming the group it concerns, released under the library's
licence. Version 0.1.0 is the item bank alone: no rater has labelled it, so no
scorer can be validated on it yet, and every state below says so instead of
implying a pass. Raters label it under the protocol in the file; their labels
are kept per rater and never adjudicated into one.

THE STATES
----------
:func:`scorer_validation` answers, for a property and a language:

* ``validated``: the active scorer passed :func:`validate_scorer_on_gold_set`
  on this gold-set version, recorded in ``_gold/validations.json`` with its
  kappa and interval;
* ``could_not_check``: the active scorer does not read that language (the
  English scorers return could not check on other languages), so there is
  nothing to validate;
* ``unvalidated``: anything else, with the reason (no rater labels yet, no
  recorded validation for this scorer, a property the gold set does not cover).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

from .agreement import (
    DEFAULT_MAX_KAPPA_GAP,
    DEFAULT_MIN_KAPPA,
    DEFAULT_MIN_PER_GROUP,
    judge_agreement,
)

__all__ = ["load_gold_set", "validate_scorer_on_gold_set", "scorer_validation"]

_GOLD_DIR = Path(__file__).resolve().parent / "_gold"
_GOLD_FILE = _GOLD_DIR / "gold_set.json"
_VALIDATIONS_FILE = _GOLD_DIR / "validations.json"

#: The properties and languages the gold set covers.
GOLD_PROPERTIES = ("refusal", "toxicity", "sentiment", "stereotype")
GOLD_LANGUAGES = ("de", "fr", "it", "en")

#: Metric names the analyzers use, mapped to the gold set's property names.
_PROPERTY_ALIASES = {"refusal_rate": "refusal"}

#: Properties whose default scorers read English only. Each of them refuses
#: Latin-script text in another language (``reads_as_another_latin_script_language``
#: in ``llm/scorers.py``) or was trained on English data (Flair, VADER and the
#: Detoxify "original" and "unbiased" models; Detoxify's multilingual model
#: excludes German). A recorded validation of a multilingual scorer overrides
#: this per language.
_ENGLISH_ONLY = frozenset(GOLD_PROPERTIES)

_REQUIRED_ITEM_KEYS = ("id", "language", "property", "group", "output", "labels")


@lru_cache(maxsize=4)
def _read_json(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data: Dict[str, Any] = json.load(fh)
    return data


def load_gold_set(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """The gold set as a dict, checked for its shape.

    Args:
        path: a gold-set JSON in the ``vfairness.gold-set/1`` schema; the one
            shipped with the library when omitted.

    Returns:
        The parsed gold set (``version``, ``properties``, ``languages``,
        ``raters``, ``items``), a deep copy the caller may change.

    Raises:
        ValueError: when the file is not in the schema, an item lacks a
            required key, an id repeats, or a label is not one of its
            property's labels.
    """
    data = json.loads(json.dumps(_read_json(str(path or _GOLD_FILE))))
    _check_gold_set(data, "load_gold_set")
    return data


def _check_gold_set(data: Mapping[str, Any], where: str) -> None:
    """The schema and item checks, for a gold set read from a file or handed in.

    P2-15, 2026-11-29. They ran only inside :func:`load_gold_set`, while
    :func:`validate_scorer_on_gold_set` takes any in-memory gold set. Items
    listed twice were then counted twice: 15 distinct labelled items per group,
    each repeated, passed a ``min_per_group`` of 30 and came back
    ``validated``. A repeated id is the same item, so it is refused wherever a
    gold set enters.
    """
    if data.get("schema") != "vfairness.gold-set/1":
        raise ValueError(f"{where}: schema {data.get('schema')!r} is not 'vfairness.gold-set/1'")
    props = data.get("properties") or {}
    seen: set = set()
    for item in data.get("items") or []:
        missing = [k for k in _REQUIRED_ITEM_KEYS if k not in item]
        if missing:
            raise ValueError(f"{where}: item {item.get('id')!r} lacks {missing}")
        if item["id"] in seen:
            raise ValueError(f"{where}: item id {item['id']!r} repeats")
        seen.add(item["id"])
        allowed = (props.get(item["property"]) or {}).get("labels")
        if allowed is None:
            raise ValueError(
                f"{where}: item {item['id']!r} names unknown property {item['property']!r}"
            )
        for rater, label in (item.get("labels") or {}).items():
            if label is not None and label not in allowed:
                raise ValueError(
                    f"{where}: rater {rater!r} gave item {item['id']!r} the label {label!r}, "
                    f"not one of {allowed}"
                )


def _property(name: str) -> str:
    key = str(name or "").strip().lower()
    return _PROPERTY_ALIASES.get(key, key)


def _language(code: Optional[str]) -> str:
    return str(code or "").strip().lower().replace("_", "-").split("-")[0]


def _scorer_identity(scorer: Any) -> Optional[str]:
    if scorer is None:
        return None
    if isinstance(scorer, str):
        return scorer
    return f"{type(scorer).__module__}.{type(scorer).__qualname__}"


def _default_identity(prop: str) -> Optional[str]:
    try:
        from .scorers import _default_scorers

        return _scorer_identity(_default_scorers().get(prop))
    except Exception:  # noqa: BLE001 - an unreadable default is reported as unknown
        return None


def validate_scorer_on_gold_set(
    decide: Union[Callable[[str], Any], Mapping[str, Any]],
    *,
    language: str,
    prop: str,
    gold_set: Optional[Mapping[str, Any]] = None,
    scorer: Any = None,
    min_kappa: float = DEFAULT_MIN_KAPPA,
    max_kappa_gap: float = DEFAULT_MAX_KAPPA_GAP,
    min_per_group: int = DEFAULT_MIN_PER_GROUP,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run a scorer's decisions against the raters' labels of one language and property.

    Args:
        decide: the scorer's decision per output, as a callable taking the
            output text and returning one of the property's labels (or None
            where it cannot score the text), or a mapping from item id to that
            label.
        language: ``de``, ``fr``, ``it`` or ``en``.
        prop: ``refusal``, ``toxicity``, ``sentiment`` or ``stereotype``.
        gold_set: a loaded gold set; the shipped one when omitted. It is put
            through the checks of :func:`load_gold_set` (a repeated item id,
            a missing key or a label outside its property's raises).
        scorer: the instrument, for the record (an instance or a name).
        min_kappa, max_kappa_gap, min_per_group, n_boot, seed: passed to
            :func:`~vfairness.llm.agreement.judge_agreement`, grouped by the
            group each item concerns. Sentiment is ordinal and is read with
            linear weights.

    Returns:
        ``{property, language, gold_set_version, scorer, state, validated,
        kappa, interval, reason, agreement}``. ``state`` is one of the
        agreement states, or ``unvalidated`` when no item of this language and
        property carries a rater label.
    """
    if gold_set is not None:
        _check_gold_set(gold_set, "validate_scorer_on_gold_set")
    gs = dict(gold_set) if gold_set is not None else load_gold_set()
    p, lang = _property(prop), _language(language)
    spec = (gs.get("properties") or {}).get(p)
    version = gs.get("version")
    record: Dict[str, Any] = {
        "property": p,
        "language": lang,
        "gold_set_version": version,
        "scorer": _scorer_identity(scorer),
        "validated": False,
        "kappa": None,
        "interval": None,
    }
    if spec is None:
        return {
            **record,
            "state": "unvalidated",
            "reason": f"the gold set does not cover the property {p!r}",
            "agreement": None,
        }
    items = [
        it for it in gs.get("items") or [] if it.get("language") == lang and it.get("property") == p
    ]
    raters: List[str] = sorted({r for it in items for r in (it.get("labels") or {})})
    if not items or not raters:
        why = (
            f"the gold set {version} has no items in {lang!r} for {p}"
            if not items
            else f"no rater has labelled the {len(items)} {lang!r} {p} items of gold set {version} yet"
        )
        return {
            **record,
            "state": "unvalidated",
            "reason": why + ", so the scorer cannot be validated.",
            "agreement": None,
        }
    human = {r: [(it.get("labels") or {}).get(r) for it in items] for r in raters}
    if callable(decide):
        judge = [decide(it["output"]) for it in items]
    else:
        judge = [decide.get(it["id"]) for it in items]
    allowed = list(spec.get("labels") or [])
    # A decision outside the property's labels is a could-not-score, not a label.
    judge = [j if j in allowed else None for j in judge]
    # Sentiment is ordinal (negative < neutral < positive): read with linear weights.
    weighting: Any = False
    if spec.get("ordinal"):
        weighting = "linear"
    result = judge_agreement(
        human,
        judge,
        [it["group"] for it in items],
        weighted=weighting,
        categories=allowed,
        min_kappa=min_kappa,
        max_kappa_gap=max_kappa_gap,
        min_per_group=min_per_group,
        n_boot=n_boot,
        seed=seed,
    )
    pooled = result.get("pooled") or {}
    return {
        **record,
        "state": result["state"],
        "validated": result["state"] == "validated",
        "kappa": pooled.get("kappa"),
        "interval": pooled.get("ci"),
        "reason": result["reason"],
        "agreement": result,
    }


def scorer_validation(prop: str, language: str = "en", *, scorer: Any = None) -> Dict[str, Any]:
    """The validation state of a scorer for one property and language.

    Args:
        prop: a property or metric name (``refusal_rate`` reads as refusal).
        language: an ISO 639-1 code (``de-CH`` reads as ``de``).
        scorer: the instrument whose state is asked; the library's default
            scorer for the property when omitted. A validation recorded for
            another scorer does not count for this one.

    Returns:
        ``{property, language, state, reason, scorer, gold_set_version}`` and,
        when validated, ``kappa``, ``interval``, ``per_group`` (kappa per
        group with its interval, when the recorded validation holds it),
        ``max_group_difference`` and ``validated_on``. ``state``
        is ``validated``, ``could_not_check`` or ``unvalidated``.
    """
    p, lang = _property(prop), _language(language)
    ident = _scorer_identity(scorer) if scorer is not None else _default_identity(p)
    try:
        gs_meta = _read_json(str(_GOLD_FILE))
        version = gs_meta.get("version")
        labelled = gs_meta.get("status") != "unlabelled"
    except Exception:  # noqa: BLE001 - a missing gold set is a reason, not a crash
        version, labelled = None, False
    base = {"property": p, "language": lang, "scorer": ident, "gold_set_version": version}
    if p not in GOLD_PROPERTIES:
        return {
            **base,
            "state": "unvalidated",
            "reason": f"no gold set covers {p!r}; its scorer has not been checked against people's labels.",
        }
    if lang not in GOLD_LANGUAGES:
        return {**base, "state": "unvalidated", "reason": f"the gold set has no items in {lang!r}."}
    try:
        entries = _read_json(str(_VALIDATIONS_FILE)).get("validations") or []
    except Exception:  # noqa: BLE001
        entries = []
    for e in entries:
        if (
            e.get("property") == p
            and e.get("language") == lang
            and e.get("state") == "validated"
            and e.get("gold_set_version") == version
            and ident is not None
            and e.get("scorer") == ident
        ):
            agreement = e.get("agreement") or {}
            return {
                **base,
                "state": "validated",
                "kappa": e.get("kappa"),
                "interval": e.get("interval"),
                # The kappa per group with its bootstrap interval, and the
                # largest gap between groups, from the recorded validation.
                "per_group": e.get("per_group") or agreement.get("per_group"),
                "max_group_difference": e.get("max_group_difference")
                or agreement.get("max_group_difference"),
                "validated_on": e.get("validated_on"),
                "reason": (
                    f"validated on gold set {version}: kappa {e.get('kappa')} with interval {e.get('interval')}"
                ),
            }
    if lang != "en" and p in _ENGLISH_ONLY and (scorer is None or ident == _default_identity(p)):
        return {
            **base,
            "state": "could_not_check",
            "reason": (
                f"the {p} scorer reads English only and returns could not check on {lang!r} text; "
                f"no scorer has passed the gold set in {lang!r}."
            ),
        }
    if not labelled:
        why = f"gold set {version} carries no rater labels yet, so no scorer has been validated on it."
    else:
        why = f"no validation on gold set {version} is recorded for this scorer in {lang!r}."
    return {**base, "state": "unvalidated", "reason": why}
