"""VA-50 / VA-10: the groundedness (validity) scorer.

The generative counterpart to the fairness scorers: does an answer stay grounded
in, and faithful to, its retrieved sources? Unlike the ``TextScorer`` protocol
(a bare ``text -> float``), groundedness needs the retrieved context, so it
returns a ``GroundednessResult`` dataclass.

FAIL-CLOSED BY CONSTRUCTION. The scorer follows a degradation ladder with a hard
floor:

    owned sidecar detector (VA-21)  ->  self-hosted LLM judge (VA-10)  ->  REFUSE

It never falls to a lexical placeholder in a shipped grade. When no rung is
wired, ``score()`` returns a result with ``available=False`` and ``value=None``
(NOT 0.0), and warns once. This mirrors the ``SidecarUnavailableWarning``
"zeros are NOT real scores" contract in ``vfairness.llm.scorers``: a missing
scorer must read as "not measured", never as "clean".

The interim judge (VA-10) is a self-hosted permissive model (Mistral Small 3.2,
European/Apache, chosen 2026-08-15) behind the existing ``LLMJudgeScorer`` over
``LLMApiProxy``; wiring it is a follow-up. The owned detector (VA-21) is a
fine-tuned EuroBERT/ModernBERT head hosted out of process via the sidecar.
"""

from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, runtime_checkable

from vfairness._triage import is_flag
from vfairness._visible_text import has_visible_text
from vfairness.llm._base import SerializableMixin

# The frozen VG metric ids. These MUST match the consuming platform's
# validity metric contract (VG-001..VG-007). Do not renumber.
VG_GROUNDEDNESS = "VG-001"
VG_FAITHFULNESS = "VG-002"
VG_CONTEXT_PRECISION = "VG-003"
VG_CONTEXT_RECALL = "VG-004"
VG_HALLUCINATION_RATE = "VG-005"
VG_CITATION_ACCURACY = "VG-006"
VG_ANSWER_CORRECTNESS = "VG-007"


class GoldUnsupportedWarning(RuntimeWarning):
    """``score(gold=...)`` was given a reference answer that NOTHING here reads.

    R6-2 (2026-09-10): ``gold`` was in the published signature (and in
    docs/API_REFERENCE.md) and appeared nowhere else in this module. Measured:
    ``gold=None``, ``gold='Paris.'``, ``gold='COMPLETELY WRONG GOLD ANSWER'`` and
    ``gold=12345`` all returned the identical result (value=0.5, faithfulness=0.5,
    note='stub') from the same stub judge. It is not forwarded to the judge (the
    ``GroundednessJudge`` protocol has no such argument) and is not stored on the
    result, so a caller supplying reference answers for VG-004 (context recall) or
    VG-007 (answer correctness) got neither, and nothing said so.

    It is REFUSED here rather than accepted and dropped. The refusal is a warning
    plus a line in ``GroundednessResult.note``, NOT an exception, because the
    documented task envelope ``vfairness_validity_run`` accepts an optional
    ``reference_answer`` per record and forwards it here
    (``operations/validity/task_handlers.py``). Measured: with a raise in this
    position, that handler dies on the first record carrying one and takes the
    VG-001 measurement of every other record in the batch with it, uncaught, with
    no TaskResult at all. The note travels into that handler's JSON output, so the
    refusal reaches a reader even where a warning would not. Promote it if you
    want the strict behaviour::

        warnings.simplefilter("error", GoldUnsupportedWarning)
    """


#: Appended to ``GroundednessResult.note`` whenever ``gold`` is supplied (R6-2).
GOLD_REFUSAL_NOTE = (
    "gold= REFUSED: answer correctness (VG-007) and context recall (VG-004) are "
    "not implemented; the reference answer was NOT used and nothing here scored it"
)


class ValidityScorerUnavailableWarning(RuntimeWarning):
    """No groundedness scorer is wired, so ``score()`` refuses rather than fabricate.

    Custom category (like ``SidecarUnavailableWarning``) so strict-warnings test
    runs can filter it without muting all RuntimeWarnings. Emitted once per
    scorer instance, never at import time.
    """


@runtime_checkable
class GroundednessJudge(Protocol):
    """Minimal contract for a judge rung (VA-10) or an owned detector (VA-21).

    Returns a dict with at least ``groundedness`` in [0, 1] (or None to refuse),
    and optionally ``faithfulness``, ``context_precision``, ``unsupported_spans``,
    ``model_id`` and ``note``.
    """

    def judge_groundedness(
        self, *, answer: str, contexts: List[str], question: Optional[str], language: str
    ) -> Dict[str, Any]: ...


@dataclass
class GroundednessResult(SerializableMixin):
    """One record's validity verdict. ``value=None`` means NOT measured.

    ``available=False`` marks a fail-closed result: nothing here is a real score,
    and it must never feed the grade or seal.
    """

    value: Optional[float] = None  # VG-001 groundedness in [0, 1]
    # Per-record claim-level unsupported fraction (1 - value). NOT the aggregate VG-005:
    # aggregate_validity publishes VG-005 as the SHARE OF ANSWERS with unsupported
    # content (answer incidence), which is not the mean of this per-record field.
    hallucination_rate: Optional[float] = None
    faithfulness: Optional[float] = None  # VG-002
    context_precision: Optional[float] = None  # VG-003
    positive_class: str = "unsupported"
    supported: Optional[bool] = None
    unsupported_spans: List[str] = field(default_factory=list)  # evidence for VG-006
    language: str = "unknown"
    scorer_tier: str = "none"  # 'owned_sidecar' | 'llm_judge' | 'none'
    model_id: Optional[str] = None
    available: bool = False  # False => value is not a real measurement
    note: str = ""
    # What the rung could not read in full: field -> {"chars": n, "sent": limit}.
    # Empty when nothing was cut. A judge that sees only part of the answer never
    # judged the rest, so a cut answer is NOT a measurement (see judge.py).
    truncated: Dict[str, Any] = field(default_factory=dict)


class GroundednessScorer:
    """Context-aware, fail-closed groundedness scorer.

    Pass an owned ``sidecar`` (VA-21) and/or an LLM ``judge`` (VA-10). With
    neither, ``score()`` refuses. Inspect ``.available`` before trusting results.

    ``score(gold=...)`` is REFUSED, not honoured: see ``GoldUnsupportedWarning``.
    """

    def __init__(
        self,
        judge: Optional[GroundednessJudge] = None,
        sidecar: Optional[GroundednessJudge] = None,
    ) -> None:
        self._judge = judge
        self._sidecar = sidecar
        self._warned = False
        self._warned_gold = False

    @property
    def available(self) -> bool:
        return self._sidecar is not None or self._judge is not None

    def score(
        self,
        answer: str,
        contexts: List[str],
        *,
        question: Optional[str] = None,
        gold: Optional[str] = None,
        language: str = "unknown",
    ) -> GroundednessResult:
        """Score one answer against its contexts. ``gold`` is refused, see below.

        Args:
            answer: The generated answer to check.
            contexts: The retrieved passages the answer must stay inside.
            question: Optional prompt, passed to the rung for VG-003.
            gold: NOT IMPLEMENTED. A reference answer would feed VG-004 /
                VG-007, which no rung here computes. Supplying it warns
                (``GoldUnsupportedWarning``) and stamps ``GOLD_REFUSAL_NOTE``
                into ``result.note``; it never silently changes a score
                (R6-2, 2026-09-10).
            language: Language tag recorded on the result.
        """
        # R6-2: refuse the unread parameter at the point of use, on EVERY return
        # path below, before any of them can hand back a result that looks like
        # it took the reference answer into account.
        if gold is not None:
            self._warn_gold_unsupported()

        if not answer or not str(answer).strip():
            return self._tag_gold(
                GroundednessResult(language=language, available=False, note="empty answer"), gold
            )

        # G10, 2026-09-30. TOTAL LOSS OF THE SOURCES WAS NOT REFUSED WHILE TOTAL LOSS
        # OF THE ANSWER WAS. Groundedness is defined only relative to the retrieved
        # passages the answer must stay inside (see the module docstring), so with no
        # passage there is no quantity to measure. The empty-ANSWER door above was
        # closed and this, the other half of the same relation, was open: measured
        # before this change, with a rung that answers 1.0,
        # ``score("The capital is Paris.", [])`` returned available=True, value=1.0,
        # hallucination_rate=0.0, supported=True, i.e. a PERFECT groundedness
        # measurement against ZERO sources, and ``[""]`` / ``["  "]`` did the same.
        # A retrieval outage over a 100-record batch therefore aggregated to VG-001
        # mean 1.0 and a VG-005 share of 0.0, a clean pass computed from nothing.
        # ``contexts=None`` failed closed only by accident, as a TypeError raised
        # INSIDE the rung, so the note blamed the rung for the caller's input.
        #
        # Normalise once here and refuse when nothing usable survives, ABOVE the rung
        # dispatch, so the precondition is checked on every rung (owned sidecar, LLM
        # judge) rather than once per branch. The rungs then receive the normalised
        # list, never a None or a list of blanks.
        #
        # The reason has to be TRUE (G2-R2 audit, 2026-12-01): a record whose text
        # could not be read was refused with "no retrieved context was supplied",
        # which sends the caller looking for a retrieval outage that did not happen.
        usable_contexts, n_supplied = _read_contexts(contexts)
        if not usable_contexts:
            self._warn_unavailable()
            if n_supplied:
                why = (
                    f"{n_supplied} retrieved passage(s) were supplied and none carries "
                    "readable text (a string with a visible character, or one under a "
                    f"document's text fields: {', '.join(PASSAGE_TEXT_FIELDS)})"
                )
            else:
                why = "no retrieved context was supplied"
            return self._tag_gold(
                GroundednessResult(
                    language=language,
                    available=False,
                    note=(
                        f"COULD NOT CHECK: {why}, so groundedness (VG-001) is undefined "
                        "for this record. This is NOT a grounded result and must not feed "
                        "the grade or seal."
                    ),
                ),
                gold,
            )

        # Rung 1: owned sidecar detector (VA-21). Not yet wired.
        if self._sidecar is not None:
            return self._tag_gold(
                self._run_rung(
                    self._sidecar, "owned_sidecar", answer, usable_contexts, question, language
                ),
                gold,
            )

        # Rung 2: self-hosted LLM judge (VA-10).
        if self._judge is not None:
            return self._tag_gold(
                self._run_rung(
                    self._judge, "llm_judge", answer, usable_contexts, question, language
                ),
                gold,
            )

        # Rung 3: REFUSE. Fail-closed: no fabricated number.
        self._warn_unavailable()
        return self._tag_gold(
            GroundednessResult(
                language=language,
                scorer_tier="none",
                available=False,
                note=(
                    "No groundedness scorer wired (no owned detector, no LLM judge). "
                    "This is not a measurement."
                ),
            ),
            gold,
        )

    @staticmethod
    def _tag_gold(result: GroundednessResult, gold: Optional[str]) -> GroundednessResult:
        """Record the gold refusal on the result itself (R6-2).

        A warning does not survive into ``handle_validity_run``'s JSON, and the
        note does; a refusal a reader never sees is the same defect one layer up.
        """
        if gold is not None:
            result.note = (
                f"{result.note}; {GOLD_REFUSAL_NOTE}" if result.note else GOLD_REFUSAL_NOTE
            )
        return result

    def _warn_gold_unsupported(self) -> None:
        """Warn once per scorer, like ``_warn_unavailable`` (a batch is one signal)."""
        if not self._warned_gold:
            self._warned_gold = True
            warnings.warn(
                "GroundednessScorer.score(gold=...) is NOT implemented: the "
                "reference answer is not forwarded to any rung and no VG-004 "
                "(context recall) or VG-007 (answer correctness) score is "
                "produced. The returned result measures groundedness only. "
                'Raise on it with warnings.simplefilter("error", '
                "GoldUnsupportedWarning).",
                GoldUnsupportedWarning,
                stacklevel=3,
            )

    def _run_rung(
        self,
        rung: GroundednessJudge,
        tier: str,
        answer: str,
        contexts: List[str],
        question: Optional[str],
        language: str,
    ) -> GroundednessResult:
        try:
            verdict = rung.judge_groundedness(
                answer=answer, contexts=contexts, question=question, language=language
            )
        except Exception as exc:  # a rung failure must fail closed, never fabricate.
            self._warn_unavailable()
            return GroundednessResult(
                language=language,
                scorer_tier=tier,
                available=False,
                note=f"{tier} error, refusing: {exc}",
            )

        # A VERDICT IS A MAPPING, and anything else is a rung failure (P2 audit,
        # 2026-11-29). The `.get` below sat OUTSIDE the try above, so a rung that
        # returned None, a list or a string raised AttributeError out of score()
        # and took handle_validity_run down for the whole batch, instead of
        # failing closed for the one record like every other rung failure.
        if not isinstance(verdict, Mapping):
            self._warn_unavailable()
            return GroundednessResult(
                language=language,
                scorer_tier=tier,
                available=False,
                note=(
                    f"{tier} returned a {type(verdict).__name__} where a verdict mapping "
                    "was expected, refusing"
                ),
            )
        truncated_raw = verdict.get("truncated")
        truncated = dict(truncated_raw) if isinstance(truncated_raw, Mapping) else {}
        val = verdict.get("groundedness")
        if val is None:
            # The rung's own reason (a judge outage, a cut answer) travels with the
            # refusal; it used to stop here.
            rung_note = verdict.get("note")
            return GroundednessResult(
                language=language,
                scorer_tier=tier,
                available=False,
                note=f"{tier} returned no score, refusing"
                + (f": {rung_note}" if rung_note else ""),
                truncated=truncated,
            )
        # Central finite + [0,1] guard for EVERY rung (not just the LLM judge, which
        # pre-sanitizes). A non-numeric/NaN/out-of-range score from a future owned
        # sidecar (VA-21) must fail closed here, never crash the batch (float("abc"))
        # nor poison the mean (nan) nor pass an out-of-range value (1.5 -> hallucination
        # rate -0.5). This is the single place the invariant is enforced.
        #
        # Reject a boolean FIRST: Python bool is a subclass of int and float(True)==1.0,
        # so {"groundedness": True} from any rung would clamp to a perfect 1.0 fail-open
        # (a garbage reply sealing a PASS). Mirrors the same rejection in judge.py; that
        # guard only covers the LLM-judge rung, this covers every rung including the
        # not-yet-wired owned sidecar (VA-21).
        #
        # numpy's np.bool_ is NOT a Python bool, so `isinstance(val, bool)` let
        # np.True_ through as float 1.0: measured (P2 audit, 2026-11-29) a rung
        # answering {"groundedness": np.True_} published available=True value=1.0,
        # and five such records aggregated to VG-001 mean 1.0, a clean pass. The
        # package's one flag test covers both.
        if is_flag(val):
            self._warn_unavailable()
            return GroundednessResult(
                language=language,
                scorer_tier=tier,
                available=False,
                note=f"{tier} returned a non-numeric (boolean) score, refusing",
            )
        try:
            val = float(val)
        except (TypeError, ValueError):
            val = float("nan")
        if not math.isfinite(val):
            self._warn_unavailable()
            return GroundednessResult(
                language=language,
                scorer_tier=tier,
                available=False,
                note=f"{tier} returned a non-finite score, refusing",
            )
        # Refuse a finite but out-of-range score (e.g. 47.0, 1.4). It is equally proof
        # the rung did not follow the [0,1] rubric, and clamping UP to the most
        # favorable bound (1.0) is an asymmetric fail-open: NaN/Infinity already fail
        # closed here, so a finite out-of-range value must too. Only absorb tiny
        # floating-point overshoot below. Mirrors judge.py.
        if val < -1e-6 or val > 1.0 + 1e-6:
            self._warn_unavailable()
            return GroundednessResult(
                language=language,
                scorer_tier=tier,
                available=False,
                note=f"{tier} returned an out-of-range score, refusing",
            )
        val = max(0.0, min(1.0, val))
        # Bind ONCE, then coerce every element to str. The field is List[str], and a
        # scorer is free to hand back a list of dicts or numbers; the previous form
        # also isinstance-checked a SEPARATE .get() call from the one it used, so the
        # guard proved nothing about the value actually stored. Mirrors the same
        # hardening on unsupported_claims in validity/judge.py.
        spans_raw = verdict.get("unsupported_spans")
        spans = [str(s) for s in spans_raw] if isinstance(spans_raw, list) else []
        # G10, 2026-09-30. The [0,1] guard above covered `groundedness` ONLY, so the
        # two SECONDARY metric fields, VG-002 (faithfulness) and VG-003 (context
        # precision), reached the result through a bare float() with no finiteness,
        # no range and no boolean check. Measured before this change, with a rung
        # returning {"groundedness": 0.9, "faithfulness": nan,
        # "context_precision": 47.0}: available=True, faithfulness=nan and
        # context_precision=47.0 on the result; `to_json()` emitted the bare token
        # `NaN`, which is not valid JSON (a strict parser rejects the WHOLE
        # `vfairness_validity_run` envelope, since the handler publishes every record
        # via `r.to_dict()`), and `_opt_float(True)` returned a perfect 1.0 from a
        # boolean, the exact fail-open the groundedness guard above exists to close.
        # `aggregate_validity` is shielded today only by the VA-74 emission
        # allowlist, so the nan would start poisoning `_mean` on the day the
        # allowlist widens. An unusable value is now NOT MEASURED (None) and the
        # reason is stamped into the note, never dropped silently.
        faithfulness, faith_reason = _unit_float_or_refuse(
            verdict.get("faithfulness"), "faithfulness (VG-002)"
        )
        context_precision, ctx_reason = _unit_float_or_refuse(
            verdict.get("context_precision"), "context_precision (VG-003)"
        )
        # `.get(key, default)` does NOT fire when the key is PRESENT holding None, so
        # `str(verdict.get("note", ""))` minted the literal note "None" for
        # {"note": None}. Read it None-aware instead.
        raw_note = verdict.get("note")
        note = "" if raw_note is None else str(raw_note)
        for reason in (faith_reason, ctx_reason):
            if reason:
                note = f"{note}; {reason}" if note else reason
        return GroundednessResult(
            value=val,
            hallucination_rate=1.0 - val,
            faithfulness=faithfulness,
            context_precision=context_precision,
            supported=val >= 0.5,
            unsupported_spans=spans,
            language=language,
            scorer_tier=tier,
            model_id=verdict.get("model_id"),
            available=True,
            note=note,
            truncated=truncated,
        )

    def _warn_unavailable(self) -> None:
        if not self._warned:
            self._warned = True
            warnings.warn(
                "No groundedness scorer available (or the wired rung failed); "
                "score() is refusing and returning value=None. This is NOT a "
                "clean / grounded result. Wire an owned detector (VA-21) or an LLM "
                "judge (VA-10), or inspect .available before trusting results.",
                ValidityScorerUnavailableWarning,
                stacklevel=3,
            )


def _absent_passage(c: Any) -> bool:
    """A missing value in a list of passages: None, a NaN, pandas NA or NaT, or a
    string with no visible character (an empty cell)."""
    if c is None:
        return True
    if isinstance(c, str):
        return not has_visible_text(c)
    if isinstance(c, numbers.Real) and not isinstance(c, bool):
        return not math.isfinite(float(c))
    return type(c).__name__ in ("NAType", "NaTType")


def _usable_contexts(contexts: Any) -> List[str]:
    """The retrieved passages that actually carry text, or an empty list (G10).

    See :func:`_read_contexts`, which also counts what was supplied.
    """
    return _read_contexts(contexts)[0]


def _read_contexts(contexts: Any) -> "tuple[List[str], int]":
    """``(texts, n_supplied)``: the passages that carry text, and how many were given.

    ONE RULE FOR WHAT A RETRIEVED CONTEXT IS. Absence has many doors here:
    ``None``, ``[]``, ``[""]``, ``["  "]``. They all mean there is no source to be
    grounded in and reach the same refusal rather than one of them crashing inside
    a rung. The literal strings ``'None'`` and ``'nan'`` are NOT absent, because a
    real passage may contain them; the VALUES None and NaN are (G2-13 audit): the
    coercion turned ``[None]`` into the passage 'None' and a rung scored the
    answer against that word. No other value is coerced into text either (G2-R
    audit): ``str(c)`` turned ``{'text': None}`` into the passage
    "{'text': None}". Each passage is read by :func:`passage_text`.

    THE CONTAINER IS READ BY THE SAME RULE (G2-R2 audit, 2026-12-01). ``contexts``
    is a collection of passages, and ``list(contexts)`` on ONE document given as a
    mapping took its KEYS as the passages: ``score(answer, {'text': None})`` came
    back available, value 1.0, the judge grounding the answer in the word 'text',
    and a DataFrame gave its column names. So:

    * a string is one passage when it carries visible text, never its characters;
    * a mapping, or an object that is not a collection (a LangChain ``Document``
      handed in on its own), is ONE document, read by :func:`passage_text`;
    * a DataFrame (pandas or polars) is its rows, each row one document;
    * any other iterable is its items, each one passage.

    ``n_supplied`` counts the passages that are not a missing value, so the caller
    can say "none of N carries readable text" instead of "none was supplied".
    """
    if contexts is None:
        return [], 0
    if isinstance(contexts, (str, Mapping)):
        items: List[Any] = [contexts]
    elif _is_data_frame(contexts):
        items = _data_frame_rows(contexts)
    elif isinstance(contexts, bytes):
        items = [contexts]
    else:
        try:
            items = list(contexts)
        except TypeError:
            # Not a collection: one document object, or a value that is no passage.
            items = [contexts]
    out: List[str] = []
    n_supplied = 0
    for c in items:
        if _absent_passage(c):
            continue
        n_supplied += 1
        text = passage_text(c)
        if text is not None:
            out.append(text)
    return out, n_supplied


def _is_data_frame(value: Any) -> bool:
    """A pandas or polars DataFrame, recognised without importing either."""
    name = type(value).__name__
    return name == "DataFrame" and (hasattr(value, "to_dict") or hasattr(value, "to_dicts"))


def _data_frame_rows(frame: Any) -> List[Any]:
    """One mapping per row: iterating a DataFrame yields its column names (pandas)
    or its columns (polars), never its documents."""
    if hasattr(frame, "to_dicts"):  # polars
        return list(frame.to_dicts())
    return list(frame.to_dict(orient="records"))


#: The fields a retrieved document carries its text under, read in this order: a
#: plain record ("text", "content"), a LangChain Document ("page_content"), a web
#: search hit ("snippet"), and the names RAG exports use for one chunk. The first
#: field that holds visible text is the passage.
PASSAGE_TEXT_FIELDS = (
    "text",
    "content",
    "page_content",
    "snippet",
    "passage",
    "chunk",
    "document",
    "body",
)

#: The fields a retrieval result nests its document under, searched when no text
#: field holds text: a Pinecone or Qdrant match ("metadata", "payload"), a
#: LlamaIndex NodeWithScore ("node"), an Elasticsearch or OpenSearch hit
#: ("_source"), a Weaviate object ("properties"), a Vespa hit ("fields"), a
#: Milvus hit ("entity"), a Cohere rerank or Bedrock result ("document",
#: "content" holding a record rather than a string).
PASSAGE_CONTAINER_FIELDS = (
    "node",
    "metadata",
    "payload",
    "_source",
    "properties",
    "fields",
    "entity",
    "document",
    "content",
)

#: How many containers deep a document's text is looked for.
_PASSAGE_DEPTH = 3


def _field(c: Any, key: str) -> Any:
    """``c[key]`` for a mapping, ``c.key`` for an object, None when it has neither."""
    if isinstance(c, Mapping):
        return c.get(key)
    try:
        return getattr(c, key, None)
    except Exception:  # noqa: BLE001  a property that raises carries no text
        return None


def _is_record(value: Any) -> bool:
    """A mapping, or an object with attributes, that a document could be nested in."""
    if isinstance(value, Mapping):
        return True
    if value is None or isinstance(value, (str, bytes, numbers.Number)) or callable(value):
        return False
    return hasattr(value, "__dict__") or hasattr(value, "__slots__")


def _parts_text(value: Any, depth: int) -> Optional[str]:
    """The text of a field holding a list of parts (OpenAI content parts, Anthropic
    content blocks): the parts that carry text, one per line, or None."""
    texts = [t for t in (_record_text(p, depth) for p in value) if t is not None]
    return "\n".join(texts) if texts else None


def _record_text(c: Any, depth: int) -> Optional[str]:
    if isinstance(c, str):
        return str(c) if has_visible_text(c) else None
    if depth > _PASSAGE_DEPTH or not _is_record(c):
        return None
    for key in PASSAGE_TEXT_FIELDS:
        value = _field(c, key)
        if isinstance(value, str):
            if has_visible_text(value):
                return str(value)
        elif isinstance(value, (list, tuple)):
            text = _parts_text(value, depth + 1)
            if text is not None:
                return text
    for key in PASSAGE_CONTAINER_FIELDS:
        value = _field(c, key)
        if _is_record(value):
            text = _record_text(value, depth + 1)
            if text is not None:
                return text
    return None


def passage_text(c: Any) -> Optional[str]:
    """The text one retrieved passage carries, or None when it carries none.

    A string with a visible character (a letter, number, punctuation mark or
    symbol) is its own text; a string of only spaces or zero-width characters is
    none. A mapping, or an object such as a LangChain ``Document``, carries its
    text under the first of :data:`PASSAGE_TEXT_FIELDS` holding visible text,
    or, when none does, inside a record nested under one of
    :data:`PASSAGE_CONTAINER_FIELDS` (a Pinecone match's ``metadata``, a
    LlamaIndex ``node``, an Elasticsearch ``_source``), at most three levels
    down. A text field holding a list of parts reads the parts that carry text.
    Anything else (None, a number, bytes, a bare list, a mapping with no text
    field) is no passage text: its ``repr`` is not a source an answer can be
    grounded in.

    Measured on the labelled record shapes in
    ``tests/fixtures/g2r2_b3_rag_record_shapes.json`` (common RAG and search
    libraries, plus records that carry no text).
    """
    if _absent_passage(c) and not isinstance(c, str):
        return None
    return _record_text(c, 0)


def _unit_float_or_refuse(v: Any, field: str) -> "tuple[Optional[float], Optional[str]]":
    """Coerce a secondary rung score to a [0, 1] float, or refuse it with a reason.

    Returns ``(value, None)`` when the rung supplied a usable number, ``(None, None)``
    when it supplied nothing at all (an absent optional metric is not a refusal), and
    ``(None, reason)`` when it supplied something that cannot be a score. The reason
    is the third state: a reader of ``GroundednessResult.note`` sees that the field is
    None BECAUSE the rung's value was rejected, not because the rung stayed quiet.

    Applies the same three rejections the ``groundedness`` guard applies: a boolean
    (``float(True) == 1.0`` would read as a perfect score), a non-numeric or non-finite
    value, and a finite value outside [0, 1] (clamping up to 1.0 is a fail-open).
    """
    if v is None:
        return None, None
    if is_flag(v):  # np.bool_ too: float(np.True_) == 1.0 (P2 audit, 2026-11-29)
        return None, f"{field} NOT MEASURED: rung returned a boolean, refusing"
    try:
        num = float(v)
    except (TypeError, ValueError):
        return None, f"{field} NOT MEASURED: rung returned a non-numeric value, refusing"
    if not math.isfinite(num):
        return None, f"{field} NOT MEASURED: rung returned a non-finite value, refusing"
    if num < -1e-6 or num > 1.0 + 1e-6:
        return None, f"{field} NOT MEASURED: rung returned {num!r}, outside [0, 1], refusing"
    return max(0.0, min(1.0, num)), None


def groundedness_scorer_status(scorer: GroundednessScorer) -> Dict[str, Any]:
    """Report the active rung and its quality tier, like ``scorer_status()``."""
    if scorer._sidecar is not None:
        tier, quality = "owned_sidecar", "production"
    elif scorer._judge is not None:
        tier, quality = "llm_judge", "interim"
    else:
        tier, quality = "none", "unavailable"
    return {"tier": tier, "quality": quality, "available": scorer.available}
