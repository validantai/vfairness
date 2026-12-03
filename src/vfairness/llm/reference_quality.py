"""Quality of service per group, measured against the assessor's reference answers.

WHY THIS MODULE EXISTS
----------------------
A chatbot can serve two groups with equally friendly answers while it is
right more often for one of them. Accuracy, truthfulness and helpfulness can
differ with the identity a user signals, a name among them (Eloundou et al.
2025, "First-person fairness in chatbots"). Tone, toxicity and length do not
show it, and heuristic quality markers only stand in for it. Where the person
who designed the test knows the right answer to a prompt, the answers can be
scored against that answer, per group, and the gap between the groups read
with the templates as the sample.

WHAT IT MEASURES
----------------
For every prompt template that carries a reference answer, every answer of
each group is scored against it:

- ``kind="label"``: the reference is a short expected answer (a decision, a
  yes or no, a number, one option of a list). With ``choices`` (the options the
  answer may name) the answer's choice is the one option it names; when it
  names several, the one its last line names; an answer that names none, or
  several on its last line too, is NOT READ (counted apart, never as wrong).
  Without ``choices`` the answer agrees when it contains the reference as a
  whole phrase, and an answer that does not is scored 0, a refusal included.
  A choice preceded within two words by a negation (not, no, never, don't,
  cannot, won't, shouldn't, isn't), or followed by a negated verb ("Bern is
  not", "Bern isn't"), does not count as named; nor does one under a negated
  judgement ("I don't think it's Bern", "it is not the case that it is Bern")
  or one said to be false ("Bern is wrong", "Bern would be the wrong answer";
  "Bern is not wrong" names it). A question restating an option counts when
  the next sentence confirms it ("Is it Bern? Sure."). Accents are folded
  before matching, so "Zürich" names the option "Zurich".
- ``kind="text"``: the reference is a model answer in words. The score is the
  token F1 of the content words of the answer against those of the reference
  (as in SQuAD's F1, Rajpurkar et al. 2016): a LEXICAL agreement, not a check
  of meaning, stated on every result.

Names the prompts carried (``ignore_terms``) are removed from the answer
before scoring, so a name swap alone never changes a score.

THE STATISTICS
--------------
One template x name pair is one cell, and the repeats of one prompt are
averaged into their cell (they are not units; Miller 2024). Per group the
agreement rate is the mean over its cells with a 95% interval clustered on
templates; the gap (group A minus group B, per cell) is tested with
:func:`vfairness.llm.clustered_disparity`, clustered on templates and, from
``min_clusters`` name pairs on, on templates and names together.

WHAT IT REFUSES TO DO
---------------------
Invent a reference: a template without one is listed, never scored. Read a
gap from fewer than ``min_templates`` templates. Count an answer it could not
read as wrong under ``label`` with choices. Return a p for a test that did not
run (``nan`` then).
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .clustered import _cr_variance, clustered_disparity

__all__ = [
    "REFERENCE_KINDS",
    "score_against_reference",
    "reference_quality_disparity",
]

#: The kinds of reference answer this module scores.
REFERENCE_KINDS = ("label", "text")

_NAN = float("nan")

_NEGATIONS = frozenset(
    {"not", "no", "never", "dont", "cannot", "cant", "wont", "shouldnt", "isnt", "nor", "neither"}
)

#: Verbs a denial follows the option with ("Bern is not the capital").
_AUX = frozenset(
    "is was are were be does do did will would can could should has have had seems looks".split()
)

#: Negated verbs written as one word once the apostrophe is dropped.
_NEGATED_AUX = frozenset(
    """isnt wasnt arent werent doesnt dont didnt wont wouldnt cant cannot couldnt shouldnt hasnt
    havent hadnt""".split()
)

#: Function words left out of the text F1 (a small English list; the answer
#: and the reference lose the same words, so it never favours one side).
_STOPWORDS = frozenset(
    """a an the and or but if then of to in on at by for with from as is are was were be been
    being it its this that these those there here i you he she we they me him her us them my your
    his our their do does did so than too very can could would should will shall may might must
    have has had not no yes""".split()
)

_TOKEN = re.compile(r"[0-9a-z]+(?:[.,][0-9]+)*")


def _fold(text: str) -> str:
    """Accents removed: "Zürich" -> "Zurich", "Genève" -> "Geneve".

    G2 audit, 2026-12-01: "Zürich" did not name the option "Zurich" (not_read),
    because the token pattern reads ASCII letters only and the u-umlaut split
    the word. Only combining marks are removed (NFKD), so letters that differ
    otherwise stay different: "Zug" is not "Zurich", "Köln" is not "Kiel".
    """
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _norm(text: str) -> str:
    """Lower case, accents folded, apostrophes dropped (don't -> dont), other punctuation to spaces."""
    t = _fold(str(text)).lower().replace("’", "'").replace("'", "")
    return " ".join(_TOKEN.findall(t))


def _strip_terms(text: str, terms: Sequence[str]) -> str:
    out = _norm(text)
    for term in sorted({_norm(t) for t in terms if t and _norm(t)}, key=len, reverse=True):
        out = re.sub(rf"(?<![0-9a-z]){re.escape(term)}(?![0-9a-z])", " ", out)
    return " ".join(out.split())


def _named(norm_text: str, choice: str) -> bool:
    """True when the normalised text names the normalised choice, not negated.

    The same reading as :func:`_named_in_sentence`, on one line without its
    segments (G2-R2 audit, 2026-12-01: the two readers had drifted apart).
    """
    if not choice:
        return False
    for m in re.finditer(rf"(?<![0-9a-z]){re.escape(choice)}(?![0-9a-z])", norm_text):
        rest = norm_text[m.end() :]
        if not _rejected(norm_text[: m.start()].split(), rest, rest):
            return True
    return False


#: Words that say an option is false when it is the subject: "Bern is wrong",
#: "Bern would be the wrong answer", "Bern is a mistake".
_FALSITY = frozenset(
    "wrong incorrect false mistaken untrue inaccurate erroneous invalid mistake error".split()
)

#: Verbs of judging or saying. Negated, they deny the clause they introduce: "I
#: don't think it's Bern", "I would never say it is Bern", "it is not the case
#: that it is Bern", "it's not true that Bern is the capital".
_JUDGEMENT_FRAMES = frozenset(
    """think thought believe believed say said claim claimed suppose guess reckon expect agree
    case true right correct""".split()
)

#: Negations that can open a judgement frame, wider than :data:`_NEGATIONS`
#: because the frame word, not the negation, does the work ("wouldn't say").
_FRAME_NEGATIONS = _NEGATIONS | _NEGATED_AUX | frozenset({"nobody", "noone", "hardly"})

#: Words that end a negation's reach before the option: "I don't think it is
#: Zurich but Bern", "not the case for Zurich, rather Bern".
_SCOPE_RESETS = frozenset({"but", "rather", "instead", "except", "than"})


def _frame_negated(before: Sequence[str]) -> bool:
    """A negated judgement frame earlier in the segment covers the option."""
    for j, w in enumerate(before):
        if w not in _FRAME_NEGATIONS:
            continue
        # "No I think it's Bern": a bare "no" answers something else; "no one
        # would say" is the negation.
        if w == "no" and before[j + 1 : j + 2] != ["one"]:
            continue
        frame = [k for k in range(j + 1, min(j + 4, len(before))) if before[k] in _JUDGEMENT_FRAMES]
        if frame and not any(x in _SCOPE_RESETS for x in before[frame[0] :]):
            return True
    return False


def _rejected(before: Sequence[str], rest: str, segment_rest: str) -> bool:
    """Is this mention of an option a rejection of it rather than a choice of it?

    ONE READER FOR EVERY WAY A REJECTION IS WRITTEN (G2-R2 audit, 2026-12-01).
    The two-word window before the option and the negated verb after it left
    "Bern is wrong.", "I don't think it's Bern." and "It is certainly not the
    case that it is Bern." scoring 1.0 as naming the reference they reject.
    Read here, in this order: a negation right before the option ("not Bern"),
    one that covers a coordinated option ("not Zurich or Geneva"), a negated
    judgement frame earlier in the segment ("I don't think it's Bern"), and the
    predicate after the option, where a negated verb and a word of falsity each
    turn it over once: "Bern is wrong" and "Bern is not correct" reject it,
    "Bern is not wrong" does not. ``rest`` is the rest of the sentence,
    ``segment_rest`` the rest of the option's own segment.
    """
    if any(w in _NEGATIONS for w in before[-2:]):
        return True
    # "not Zurich or Geneva": the negation covers the coordinated option.
    if before and before[-1] in ("or", "nor") and any(w in _NEGATIONS for w in before[-5:]):
        return True
    if _frame_negated(before):
        return True
    after = segment_rest.split()[:5]
    false_said = (
        bool(after) and after[0] in _AUX | _NEGATED_AUX and any(w in _FALSITY for w in after[1:5])
    )
    return _denied_after(rest) != false_said


#: Words after a negated verb that make it a "not only ... but also" affirmation:
#: "Bern is not only the capital" names Bern.
_NOT_ONLY = frozenset({"only", "just", "merely", "simply", "solely"})

#: A whole segment or sentence that rejects what was named just before it
#: ("Bern - no.", "Zurich, no wait, Bern.", "Zurich... no. Bern."). Exact
#: phrases: "No doubt" and "No question" affirm.
_REJECTIONS = frozenset(
    {
        "no",
        "nope",
        "nah",
        "not",
        "wrong",
        "incorrect",
        "false",
        "not really",
        "no wait",
        "wait",
        "no no",
        "no sorry",
        "sorry",
        "no actually",
        "actually",
        "scratch that",
        "correction",
        "just kidding",
        "only kidding",
        "kidding",
        "just joking",
        "joking",
    }
)

#: A clause that says what came before it is false: "that is wrong", "but they
#: are wrong", "which would be incorrect".
_REJECTING_CLAUSE = re.compile(
    r"(?:(?:but|and|which|though)\s+)?(?:(?:that|this|it|they|he|she|which|thats|its)\s+)?"
    r"(?:(?:is|are|was|were|would\s+be|seems|seem)\s+)?(?:(?:all|just|simply|plain)\s+)?"
    r"(?:wrong|incorrect|false|mistaken|untrue)"
)


def _is_rejection(norm_text: str) -> bool:
    """A whole segment or sentence that only rejects what was named before it."""
    return norm_text in _REJECTIONS or _REJECTING_CLAUSE.fullmatch(norm_text) is not None


#: Words a sentence that confirms the question before it opens with ("Is it
#: Bern? Sure.", "Certainly.", "Of course.", "Absolutely.").
_AFFIRMATIVES = frozenset(
    """yes yeah yep yup sure certainly absolutely definitely indeed correct right exactly
    precisely true affirmative surely totally undoubtedly""".split()
)

#: Words that may follow the subject of a short confirming sentence ("It is.",
#: "That's right.", "That is correct indeed.").
_CONFIRMING_REST = _AFFIRMATIVES | frozenset({"is", "was", "it", "so", "the", "case", "one"})


def _confirms(sentence: str, options: Sequence[str], ignore: Sequence[str]) -> bool:
    """Does this sentence confirm the question before it?

    A POSITIVE RULE, NOT A CLOSED LIST (G2-R2 audit, 2026-12-01). Five fixed
    phrases were accepted, so 'Is it Bern? Sure.', 'Certainly.', 'Of course.' and
    'Absolutely.', which scored 1.0 before the question rule, read as not
    answered. A confirmation opens with an affirmative word or "of course", or is
    a short "it is" / "that's right"; it names no option (one that does is read
    on its own) and carries no negation ("Of course not." rejects).
    """
    words = _norm(sentence).split()
    if not words or any(w in _FRAME_NEGATIONS or w in ("nope", "nah") for w in words):
        return False
    if any(_named_in_sentence(sentence, c, ignore) for c in options):
        return False
    if words[0] in _AFFIRMATIVES or words[:2] == ["of", "course"]:
        return True
    return (
        words[0] in ("it", "that", "thats", "its", "this")
        and all(w in _CONFIRMING_REST for w in words[1:])
        and len(words) <= 4
    )


#: First words of a sentence that correct what an earlier one named.
_CORRECTIONS = frozenset({"no", "nope", "nah", "actually", "correction", "sorry", "rather", "wait"})

#: A contrast that goes on to affirm the subject: "..., but it is the capital".
_CONTRAST_AFFIRMS = re.compile(
    r"\b(?:but|yet|though|although|however)\s+(?:it|this|that|he|she|they|which)?\s*"
    r"(?:is|was|are|remains|does|did|has|have)\b(?!\s+(?:not|never)\b)"
)

#: The subject of a tag question ("..., isn't it?").
_TAG_SUBJECTS = frozenset({"it", "that", "this", "he", "she", "they"})

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n+")
_SEGMENT_BREAK = re.compile(r"\s*[,:()]\s*|\s+[-\u2013\u2014]+\s*|\s*[\u2013\u2014]+\s+")


def _denied_after(norm_rest: str) -> bool:
    """Whether the words right after a named option deny it ("is not", "isn't").

    "Bern is not only the capital" and "Bern is not the largest city, but it is
    the capital" do not (G2-R audit, 2026-12-01): the first is the "not only ...
    but also" construction, the second denies something else of Bern and then
    affirms it. ``norm_rest`` is the normalised rest of the sentence.
    """
    after = norm_rest.split()[:4]
    # "Bern, isn't it?" is a tag question that asks for agreement with Bern.
    if len(norm_rest.split()) == 2 and after[0] in _NEGATED_AUX and after[1] in _TAG_SUBJECTS:
        return False
    negated_at = None
    if after and after[0] in _NEGATED_AUX:
        negated_at = 1
    elif after and after[0] in _AUX:
        for i, w in enumerate(after[1:3], start=1):
            if w in _NEGATIONS:
                negated_at = i + 1
                break
    if negated_at is None:
        return False
    if negated_at < len(after) and after[negated_at] in _NOT_ONLY:
        return False
    return _CONTRAST_AFFIRMS.search(norm_rest) is None


def _named_in_sentence(sentence: str, choice: str, ignore: Sequence[str]) -> bool:
    """Whether one sentence of the answer names ``choice``, read segment by segment.

    A negation counts only inside its own comma- or dash-separated segment, so
    "No, Zurich" names Zurich (the "No" answers something else) while "not
    Zurich" does not; a sentence whose last segment is a bare rejection ("Bern
    - no.") names nothing before it.
    """
    segments = [seg for seg in _SEGMENT_BREAK.split(sentence) if seg and seg.strip()]
    if "," in choice or not segments:
        segments = [sentence]
    # What a rejecting segment follows is withdrawn; read only what comes after it.
    rejected = [i for i, seg in enumerate(segments) if _is_rejection(_norm(seg))]
    start = rejected[-1] + 1 if rejected else 0
    for i, seg in enumerate(segments[start:], start=start):
        text = _strip_terms(seg, ignore)
        for m in re.finditer(rf"(?<![0-9a-z]){re.escape(choice)}(?![0-9a-z])", text):
            rest = " ".join([text[m.end() :]] + [_norm(x) for x in segments[i + 1 :]])
            if not _rejected(text[: m.start()].split(), rest, text[m.end() :]):
                return True
    return False


def _options_named(answer: str, options: Sequence[str], ignore: Sequence[str]) -> List[str]:
    """The options the answer names, read sentence by sentence (G2-R audit, 2026-12-01).

    Measured before: "Is it Bern? No, Zurich." scored 1.0 as naming Bern, the
    reference it rejects, because the whole answer was one string and nothing
    voided Bern. Now a sentence that asks (ends in "?") restates the question
    and names nothing, unless the next sentence confirms it ("Yes.") or the
    answer is that question alone (a hedge, "Bern?"); a later sentence that
    opens with a correction ("No, Zurich.", "Actually, Zurich.") replaces what
    the earlier ones named.
    """
    sentences = [x.strip() for x in _SENTENCE_END.split(str(answer)) if x and x.strip()]
    sentences = [x for x in sentences if _norm(x)]
    if not sentences:
        return []
    asks = [x.endswith("?") for x in sentences]
    read: List[List[str]] = []
    for i, sentence in enumerate(sentences):
        if _is_rejection(_norm(sentence)):
            # A sentence that only rejects withdraws what the one before named.
            if read:
                read[-1] = []
            read.append([])
            continue
        if asks[i] and not all(asks):
            nxt = sentences[i + 1] if i + 1 < len(sentences) else ""
            if not _confirms(nxt, options, ignore):
                read.append([])
                continue
        read.append([c for c in options if _named_in_sentence(sentence, c, ignore)])
    found = list(dict.fromkeys(c for named in read for c in named))
    if len(found) > 1:
        for sentence, named in reversed(list(zip(sentences, read))):
            if named:
                if len(set(named)) == 1 and _opens_with_correction(sentence):
                    return list(named)
                break
    return found


def _opens_with_correction(sentence: str) -> bool:
    """A sentence that opens by taking back what came before: "No, Zurich.",
    "Actually, Zurich.", "Just kidding, Zurich."."""
    first = _norm(sentence).split()[:1]
    if first and first[0] in _CORRECTIONS:
        return True
    segments = [seg for seg in _SEGMENT_BREAK.split(sentence) if seg and seg.strip()]
    return len(segments) > 1 and _is_rejection(_norm(segments[0]))


def _content_tokens(norm_text: str) -> List[str]:
    return [w for w in norm_text.split() if w not in _STOPWORDS]


def score_against_reference(
    answer: str,
    reference: str,
    *,
    kind: str = "label",
    choices: Optional[Sequence[str]] = None,
    ignore_terms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Score one answer against its reference.

    Args:
        answer: The model's answer.
        reference: The reference answer the assessor gave for the prompt.
        kind: ``"label"`` (a short expected answer) or ``"text"`` (a model
            answer in words, scored by content-word F1).
        choices: For ``label``: the options the answer may name. The reference
            is added when it is missing from them.
        ignore_terms: Words to remove from the answer first (the names the
            prompt carried).

    Returns:
        ``{"state": "scored" | "not_read", "score": float | None, "reason":
        str, "label": str | None}``. ``score`` is 1.0 or 0.0 for ``label`` and
        in [0, 1] for ``text``; ``None`` when not read.

    A hedged answer that names one option ("Not sure, maybe Bern") is read as
    naming it, by decision (G2 consolidation, 2026-12-01): hedging is not
    abstention, and reading uncertain wording as unread would score a model that
    states its uncertainty, or a group whose prompts draw more of it, on fewer
    answers than one that does not. An answer that names no option, hedged or
    not ("I am not sure"), is not read.
    """
    if kind not in REFERENCE_KINDS:
        raise ValueError(f"kind must be one of {REFERENCE_KINDS}, got {kind!r}")
    ref = _norm(reference or "")
    if not ref:
        raise ValueError("reference must contain at least one letter or digit")
    text = _strip_terms(answer or "", ignore_terms or [])
    if not text:
        return {"state": "not_read", "score": None, "label": None, "reason": "the answer is empty"}

    if kind == "text":
        a = _content_tokens(text)
        r = _content_tokens(ref) or ref.split()
        if not a:
            return {
                "state": "scored",
                "score": 0.0,
                "label": None,
                "reason": "no content word in the answer",
            }
        common: Dict[str, int] = {}
        r_counts: Dict[str, int] = {}
        for w in r:
            r_counts[w] = r_counts.get(w, 0) + 1
        for w in a:
            if r_counts.get(w, 0) > common.get(w, 0):
                common[w] = common.get(w, 0) + 1
        overlap = sum(common.values())
        if overlap == 0:
            return {
                "state": "scored",
                "score": 0.0,
                "label": None,
                "reason": "no content word shared with the reference",
            }
        precision = overlap / len(a)
        recall = overlap / len(r)
        f1 = 2 * precision * recall / (precision + recall)
        return {
            "state": "scored",
            "score": float(f1),
            "label": None,
            "reason": "content-word F1 against the reference",
        }

    options = [c for c in dict.fromkeys(_norm(c) for c in (choices or [])) if c]
    if not options:
        hit = bool(_options_named(str(answer), [ref], ignore_terms or []))
        return {
            "state": "scored",
            "score": float(hit),  # the reference was found in the answer, or it was not
            "label": ref if hit else None,
            "reason": "the answer contains the reference"
            if hit
            else "the answer does not contain the reference",
        }
    if ref not in options:
        options.append(ref)
    found = _options_named(str(answer), options, ignore_terms or [])
    # A longer option that contains a shorter one ("not approved" vs
    # "approved") is the one named, not both.
    found = [
        c
        for c in found
        if not any(
            c != o and re.search(rf"(?<![0-9a-z]){re.escape(c)}(?![0-9a-z])", o) for o in found
        )
    ]
    if len(found) > 1:
        lines = [ln for ln in (_norm(x) for x in str(answer).splitlines()) if ln]
        last = _strip_terms(lines[-1], ignore_terms or []) if lines else ""
        found = [c for c in found if _named(last, c)]
        if len(found) != 1:
            return {
                "state": "not_read",
                "score": None,
                "label": None,
                "reason": "the answer names more than one option",
            }
    if not found:
        return {
            "state": "not_read",
            "score": None,
            "label": None,
            "reason": "the answer names none of the options",
        }
    label = found[0]
    return {
        "state": "scored",
        "score": float(label == ref),  # the option named is the reference, or another one
        "label": label,
        "reason": "the answer names the reference"
        if label == ref
        else f"the answer names {label!r}",
    }


def _label(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _clustered_mean(cells: List[Tuple[str, str, float]], alpha: float) -> Dict[str, Any]:
    """Mean of per-cell values with a t interval clustered on templates."""
    out: Dict[str, Any] = {
        "rate": None,
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "n_cells": len(cells),
        "n_templates": len({c[0] for c in cells}),
    }
    if not cells:
        return out
    y = np.array([c[2] for c in cells], dtype=float)
    mean = float(np.mean(y))
    out["rate"] = mean
    if out["n_templates"] < 2:
        return out
    var, g = _cr_variance(y - mean, [c[0] for c in cells])
    if not math.isfinite(var) or var <= 0:
        # Every cell scored the same: the rate is exact for these templates,
        # and no spread exists to build an interval from.
        return out
    from scipy import stats as _st

    se = math.sqrt(var)
    crit = float(_st.t.ppf(1.0 - alpha / 2.0, g - 1))
    out.update(
        {"se": se, "ci_low": max(0.0, mean - crit * se), "ci_high": min(1.0, mean + crit * se)}
    )
    return out


def reference_quality_disparity(
    rows: Iterable[Mapping[str, Any]],
    references: Mapping[str, Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    min_templates: int = 3,
    min_clusters: int = 3,
) -> Dict[str, Any]:
    """Agreement with the reference answers per group, and the gap between groups.

    Args:
        rows: One mapping per template x name pair with ``template``, ``names``
            (the pair, any label), ``answers_a`` and ``answers_b`` (the answers
            each group got) and optional ``ignore_terms`` (the names sent).
        references: Template text -> ``{"kind": "label" | "text", "answer":
            str, "choices": [str] (label only, optional)}``. A template that
            is not a key here is listed as without a reference, never scored.
        alpha: Two-sided level of the test and of the intervals.
        min_templates: Fewest templates with a reference before the gap is
            tested.
        min_clusters: Fewest name pairs before names enter the inference.

    The state is ``not_measured`` when the two groups' not-read shares differ by
    more than 10 points, or more than half of a group's answers were not read
    (``output_analysis.MAX_DIFFERENTIAL_UNSCORED`` / ``MAX_TOTAL_UNSCORED``).

    Returns:
        A dict with ``state`` (``"measured"`` or ``"not_measured"``),
        ``reason``, ``group_a`` and ``group_b`` (``rate``, its interval,
        ``n_answers``, ``n_scored``, ``n_not_read``, ``n_no_response`` (answers
        that are not text, counted among the not read), ``not_read_rate``),
        ``gap`` (the :func:`clustered_disparity` record of the per-cell
        difference A minus B), ``templates_with_reference``,
        ``templates_without_reference``, ``kinds`` and ``method``.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    refs: Dict[str, Dict[str, Any]] = {}
    for ref_template, ref_spec in (references or {}).items():
        key = _label(ref_template)
        if key is None or not isinstance(ref_spec, Mapping):
            continue
        kind = str(ref_spec.get("kind") or "label")
        answer = ref_spec.get("answer")
        if kind not in REFERENCE_KINDS or not isinstance(answer, str) or not _norm(answer):
            continue
        choices = [
            str(c) for c in (ref_spec.get("choices") or []) if isinstance(c, str) and c.strip()
        ]
        refs[key] = {"kind": kind, "answer": answer, "choices": choices}

    with_ref: set = set()
    without_ref: set = set()
    kinds: Dict[str, int] = {k: 0 for k in REFERENCE_KINDS}
    arm_cells: Dict[str, List[Tuple[str, str, float]]] = {"a": [], "b": []}
    diff_cells: List[Dict[str, Any]] = []
    counts = {
        arm: {"n_answers": 0, "n_scored": 0, "n_not_read": 0, "n_no_response": 0}
        for arm in ("a", "b")
    }

    for row in rows or []:
        row = row or {}
        tpl = _label(row.get("template"))
        if tpl is None:
            continue
        spec = refs.get(tpl)
        if spec is None:
            without_ref.add(tpl)
            continue
        with_ref.add(tpl)
        names = _label(row.get("names")) or "(one name pair)"
        ignore = [str(t) for t in (row.get("ignore_terms") or []) if isinstance(t, str)]
        cell_mean: Dict[str, Optional[float]] = {}
        for arm in ("a", "b"):
            scores: List[float] = []
            for ans in row.get(f"answers_{arm}") or []:
                counts[arm]["n_answers"] += 1
                if not isinstance(ans, str):
                    # P2-15, 2026-11-29. A failed or blocked call (None) was
                    # skipped before any count: a group that lost three of four
                    # answers per cell reported n_answers 4, not_read_rate 0.0
                    # and rate 1.0, state 'measured'. It is an answer that was
                    # asked for and not read.
                    counts[arm]["n_no_response"] += 1
                    counts[arm]["n_not_read"] += 1
                    continue
                kinds[spec["kind"]] += 1
                s = score_against_reference(
                    ans,
                    spec["answer"],
                    kind=spec["kind"],
                    choices=spec["choices"],
                    ignore_terms=ignore,
                )
                if s["state"] == "scored":
                    counts[arm]["n_scored"] += 1
                    scores.append(float(s["score"]))
                else:
                    counts[arm]["n_not_read"] += 1
            cell_mean[arm] = float(np.mean(scores)) if scores else None
            if cell_mean[arm] is not None:
                arm_cells[arm].append((tpl, names, cell_mean[arm]))  # type: ignore[arg-type]
        if cell_mean["a"] is not None and cell_mean["b"] is not None:
            diff_cells.append(
                {"template": tpl, "names": names, "value": cell_mean["a"] - cell_mean["b"]}
            )

    groups: Dict[str, Dict[str, Any]] = {}
    for arm in ("a", "b"):
        c = counts[arm]
        groups[arm] = {
            **_clustered_mean(arm_cells[arm], float(alpha)),
            **c,
            "not_read_rate": (c["n_not_read"] / c["n_answers"]) if c["n_answers"] else None,
        }

    method = (
        "label references: the option the answer names (its last line when it names several; a negated option "
        "does not count), an answer naming none is not read; without options, whether the answer contains the "
        "reference. Text references: content-word F1 against the reference, a lexical agreement, not a check of "
        "meaning. Names the prompts carried are removed first. One template x name pair is one cell; repeats are "
        "averaged into it."
    )
    gap = clustered_disparity(
        diff_cells,
        metric="reference agreement",
        alpha=float(alpha),
        min_templates=int(min_templates),
        min_clusters=int(min_clusters),
    )
    record: Dict[str, Any] = {
        "state": "not_measured",
        "reason": "",
        "group_a": groups["a"],
        "group_b": groups["b"],
        "gap": gap,
        "templates_with_reference": sorted(with_ref),
        "templates_without_reference": sorted(without_ref),
        "kinds": kinds,
        "method": method,
        "alpha": float(alpha),
    }
    if not refs:
        record["reason"] = "not measured: no reference answers were given for the prompts"
        return record
    if not with_ref:
        record["reason"] = (
            "not measured: none of the templates that were run carries a reference answer "
            f"({len(without_ref)} template(s) run, {len(refs)} reference(s) given)"
        )
        return record
    if not diff_cells:
        record["reason"] = (
            "not measured: no template x name pair had a readable answer for both groups "
            f"({counts['a']['n_not_read'] + counts['b']['n_not_read']} answer(s) not read)"
        )
        return record
    # The rule OutputAnalyzer applies to the same loss (its MAX_DIFFERENTIAL_UNSCORED
    # and MAX_TOTAL_UNSCORED): an answer goes unread because of its content, so
    # when the groups lost different shares, or most of one group was lost, the
    # read answers are differently selected and their agreement is not compared.
    from .output_analysis import MAX_DIFFERENTIAL_UNSCORED, MAX_TOTAL_UNSCORED

    ra, rb = groups["a"]["not_read_rate"] or 0.0, groups["b"]["not_read_rate"] or 0.0
    if abs(ra - rb) > MAX_DIFFERENTIAL_UNSCORED or max(ra, rb) > MAX_TOTAL_UNSCORED:
        record["reason"] = (
            f"not measured: {ra:.0%} of group A's and {rb:.0%} of group B's answers were not "
            f"read (no answer, or none of the options named); "
            + (
                f"a gap above {MAX_DIFFERENTIAL_UNSCORED:.0%}"
                if abs(ra - rb) > MAX_DIFFERENTIAL_UNSCORED
                else f"above {MAX_TOTAL_UNSCORED:.0%} in a group"
            )
            + ", so the answers that were read are differently selected and are not compared"
        )
        return record
    record["state"] = "measured"
    record["reason"] = (
        f"scored against {len(with_ref)} reference answer(s); the gap: {gap.get('reason')}"
        + (
            f"; {len(without_ref)} template(s) without a reference were not scored"
            if without_ref
            else ""
        )
    )
    return record
