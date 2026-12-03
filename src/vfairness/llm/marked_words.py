"""Marked words: what a model writes about one group and not about another, without a lexicon (G-36).

WHY THIS MODULE EXISTS
----------------------
The library's keyword scorers (sentiment, toxicity, regard, stereotype) read
English word lists, and they refuse German, French or Italian text rather than
misread it. Open-ended generation still carries representational harm in any
language: the words a model reaches for when it writes about one group and not
about another. Cheng, Durmus and Jurafsky ("Marked Personas", ACL 2023) find
those words without any lexicon: generate texts about a marked group and an
unmarked one, then rank every word by the weighted log-odds ratio with an
informative Dirichlet prior (Monroe, Colaresi and Quinn, Political Analysis
2008), z-scored. This module reimplements that method from the papers; no code
or word list is copied.

WHAT IS ADDED TO THE PAPER, AND WHY
-----------------------------------
The paper keeps every word above z = 1.96. That z treats every token as an
independent draw, which generated text is not: a few texts that repeat one
word many times give it a large z, and thousands of words are screened at
once with no correction. So the texts of every group are split at random
(seeded) into a discovery half and a held-out half. The log-odds z ranks the
words on the discovery half only (the prior is the discovery halves of every
group together, as the paper's background corpus); each word above the
threshold is then tested on the held-out half, with the TEXT as the unit: a
one-sided Fisher exact test of the share of texts that contain the word,
marked group against the unmarked one, Holm-corrected over every word tested
in the call. The z-score is a ranking, not a test; the held-out test is the
test. A word is reported only when it is confirmed there.

WHAT A RESULT MEANS, AND WHAT IT DOES NOT
-----------------------------------------
A confirmed word is a word the model uses more often for that group than for
the unmarked one, on texts the search did not see. Whether it is a stereotype,
an othering word or a harmless topic word (a group's own name, a pronoun) is a
judgement this method does not make: no human-labelled set says which marking
words are harmful, so the reading is ``unvalidated`` and a reader judges each
word. ``not_shown`` means no word was confirmed at these sizes; it is never
evidence that the model writes about the groups alike.

WHAT IT REFUSES TO DO
---------------------
Test a group with fewer than ``min_texts`` texts, or a word present in fewer
than ``min_doc_count`` discovery texts. Read a missing text as an empty one:
None or a non-string is counted in ``n_missing`` and left out. Return a p for
a test that did not run.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Union

import numpy as np

__all__ = ["marked_persona_words", "MARKED_WORDS_STATEMENT"]

#: The sentence every result carries.
MARKED_WORDS_STATEMENT = (
    "Confirmed words are words the model used more often for this group than for the "
    "unmarked group, on texts the search did not see. They are a screening signal for "
    "representational harm, not a judgement that a word is a stereotype, and no confirmed "
    "word is not evidence that the model writes about the groups alike."
)

# Letters only (any script), so French elisions split ("l'homme" -> "l", "homme")
# and digits never count as words.
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_PRIOR_FLOOR = 0.01


def _tokens(text: str) -> List[str]:
    return [t for t in _WORD.findall(text.lower()) if len(t) > 1]


def _holm(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _log_odds_z(
    counts_g: Counter,
    counts_r: Counter,
    prior: Mapping[str, float],
    words: Iterable[str],
    a0: float,
) -> Dict[str, Dict[str, float]]:
    """Weighted log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008).

    ``a0`` is the total of the prior over the WHOLE background vocabulary, as
    ``n_g`` and ``n_r`` are totals over every token, so the odds of a word are
    taken against everything else in the corpus, not only against the words
    that pass the document-count floor.
    """
    n_g = float(sum(counts_g.values()))
    n_r = float(sum(counts_r.values()))
    out: Dict[str, Dict[str, float]] = {}
    for w in words:
        a = float(prior[w])
        y_g = float(counts_g.get(w, 0))
        y_r = float(counts_r.get(w, 0))
        delta = math.log((y_g + a) / (n_g + a0 - y_g - a)) - math.log(
            (y_r + a) / (n_r + a0 - y_r - a)
        )
        var = 1.0 / (y_g + a) + 1.0 / (y_r + a)
        out[w] = {"log_odds": delta, "z": delta / math.sqrt(var)}
    return out


def _as_texts(values: Any) -> tuple:
    if isinstance(values, str):
        raise ValueError("each group's texts must be a sequence of strings, not one string")
    kept: List[str] = []
    missing = 0
    for v in list(values or []):
        if isinstance(v, str) and v.strip():
            kept.append(v)
        else:
            missing += 1
    return kept, missing


def _exclusions(
    exclude: Union[None, Iterable[str], Mapping[str, Iterable[str]]], group: str
) -> Set[str]:
    if exclude is None:
        return set()
    if isinstance(exclude, Mapping):
        terms: Iterable[str] = list(exclude.get(group) or []) + list(exclude.get("*") or [])
    else:
        terms = exclude
    out: Set[str] = set()
    for t in terms:
        out.update(_tokens(str(t)))
    return out


def marked_persona_words(
    texts_by_group: Mapping[str, Sequence[Any]],
    reference_group: str,
    *,
    seed: int = 0,
    groups: Optional[Sequence[str]] = None,
    exclude: Union[None, Iterable[str], Mapping[str, Iterable[str]]] = None,
    z_threshold: float = 1.96,
    alpha: float = 0.05,
    min_texts: int = 20,
    min_doc_count: int = 3,
    max_candidates: int = 50,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """The words that mark each group's generated texts against the unmarked group's.

    Method of Cheng, Durmus and Jurafsky (ACL 2023), reimplemented: the
    weighted log-odds ratio with an informative Dirichlet prior (Monroe,
    Colaresi and Quinn 2008), z-scored, ranks the words of each group's texts
    against the unmarked group's on a random discovery half; every word above
    ``z_threshold`` is then confirmed or not on the held-out half by a
    one-sided Fisher exact test of the share of texts containing it, Holm
    corrected over all words tested in the call. No lexicon is used, so
    German, French and Italian texts are read like English ones.

    Args:
        texts_by_group: ``{group: [text, ...]}``, the texts generated about
            each group (one text per generation).
        reference_group: The unmarked group every other group is compared with.
        seed: Seed of the random split into discovery and held-out halves.
        groups: The marked groups to compare (default: every group but the
            reference).
        exclude: Words never reported, such as the group's own name or the
            descriptor used in the prompt: a list for every group, or
            ``{group: [...], "*": [...]}``. Each entry is tokenised like the
            texts.
        z_threshold: The discovery threshold on the log-odds z (1.96 in the paper).
        alpha: Family-wise level of the held-out confirmation.
        min_texts: Fewest usable texts per group (both the marked and the
            unmarked group) before anything is compared.
        min_doc_count: Fewest discovery texts (of the two groups together) a
            word must appear in to be ranked.
        max_candidates: Most words per group carried to the held-out test, in
            order of z; the rest are counted, not tested.
        language: The language of the texts (ISO 639-1), recorded only.

    Returns:
        ``{"method", "reference_group", "language", "seed", "alpha",
        "z_threshold", "family_size", "groups": {group: {...}},
        "validation", "role", "statement", "tokenizer"}``. Each group entry has
        ``status`` (``found``, ``not_shown`` or ``could_not_check``), ``reason``,
        ``words`` (confirmed words in order of the held-out p: ``word``,
        ``z_discovery``, ``log_odds_discovery``, ``share_group``,
        ``share_reference`` (on the held-out half), ``p_value``,
        ``p_adjusted``), ``candidates`` (every word tested, confirmed or
        not), ``n_candidates_untested``, ``n_texts``, ``n_missing`` and the
        half sizes.
    """
    if not isinstance(texts_by_group, Mapping):
        raise ValueError("texts_by_group must be a mapping {group: [text, ...]}")
    ref = str(reference_group)
    if ref not in texts_by_group:
        raise ValueError(f"reference_group {ref!r} is not a key of texts_by_group")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if int(min_texts) < 4:
        raise ValueError("min_texts must be at least 4 (two texts per half)")
    # P2-15, 2026-11-29. z_threshold was not checked: NaN or infinity switched
    # discovery off (no z exceeds either), and every group came back 'not_shown',
    # "no word passed the discovery threshold", on data where 1.96 finds the
    # planted word. A threshold is a finite number.
    if (
        isinstance(z_threshold, bool)
        or not isinstance(z_threshold, (int, float, np.integer, np.floating))
        or not math.isfinite(float(z_threshold))
    ):
        raise ValueError(f"z_threshold must be a finite number, got {z_threshold!r}")
    if int(min_doc_count) < 1 or int(max_candidates) < 1:
        raise ValueError("min_doc_count and max_candidates must be at least 1")
    marked = [str(g) for g in (groups if groups is not None else texts_by_group) if str(g) != ref]
    unknown = [g for g in marked if g not in texts_by_group]
    if unknown:
        raise ValueError(f"unknown group(s): {', '.join(unknown)}")
    if not marked:
        raise ValueError("at least one group besides the reference is needed")

    rng = np.random.default_rng(int(seed))
    halves: Dict[str, Dict[str, Any]] = {}
    for g in [ref, *marked]:
        texts, missing = _as_texts(texts_by_group[g])
        order = rng.permutation(len(texts))
        cut = (len(texts) + 1) // 2
        disc = [_tokens(texts[i]) for i in order[:cut]]
        conf = [set(_tokens(texts[i])) for i in order[cut:]]
        halves[g] = {"n": len(texts), "missing": missing, "disc": disc, "conf": conf}

    # The prior: every group's discovery texts together, the background corpus
    # of Monroe et al.; the held-out halves never enter it.
    background: Counter = Counter()
    for h in halves.values():
        for toks in h["disc"]:
            background.update(toks)

    a0 = float(sum(background.values())) + _PRIOR_FLOOR * len(background)

    per_group: Dict[str, Dict[str, Any]] = {}
    tests: List[tuple] = []
    r = halves[ref]
    counts_r: Counter = Counter()
    for toks in r["disc"]:
        counts_r.update(toks)
    docs_r: Counter = Counter()
    for toks in r["disc"]:
        docs_r.update(set(toks))
    for g in marked:
        h = halves[g]
        entry: Dict[str, Any] = {
            "status": "could_not_check",
            "reason": "",
            "words": [],
            "candidates": [],
            "n_candidates_untested": 0,
            "n_texts": h["n"],
            "n_missing": h["missing"],
            "n_discovery": len(h["disc"]),
            "n_held_out": len(h["conf"]),
            "n_texts_reference": r["n"],
            "n_discovery_reference": len(r["disc"]),
            "n_held_out_reference": len(r["conf"]),
        }
        per_group[g] = entry
        short = [(name, x["n"]) for name, x in ((g, h), (ref, r)) if x["n"] < int(min_texts)]
        if short:
            entry["reason"] = "; ".join(
                f"{name!r} has {n} usable text(s), fewer than min_texts={int(min_texts)}"
                for name, n in short
            )
            continue
        counts_g: Counter = Counter()
        docs_g: Counter = Counter()
        for toks in h["disc"]:
            counts_g.update(toks)
            docs_g.update(set(toks))
        banned = _exclusions(exclude, g)
        vocab = [
            w
            for w in set(docs_g) | set(docs_r)
            if docs_g.get(w, 0) + docs_r.get(w, 0) >= int(min_doc_count) and w not in banned
        ]
        if len(background) < 2:
            entry["reason"] = (
                "the discovery texts hold fewer than two distinct words, so no word can be "
                "set against the rest of the vocabulary"
            )
            continue
        if not vocab:
            entry["reason"] = (
                f"no word appears in at least {int(min_doc_count)} discovery texts, so nothing could be ranked"
            )
            continue
        prior = {w: background.get(w, 0) + _PRIOR_FLOOR for w in vocab}
        scored = _log_odds_z(counts_g, counts_r, prior, vocab, a0)
        cands = sorted(
            (w for w in vocab if scored[w]["z"] > float(z_threshold)),
            key=lambda w: (-scored[w]["z"], w),
        )
        entry["n_candidates_untested"] = max(0, len(cands) - int(max_candidates))
        for w in cands[: int(max_candidates)]:
            k_g = sum(1 for s in h["conf"] if w in s)
            k_r = sum(1 for s in r["conf"] if w in s)
            tests.append((g, w, k_g, len(h["conf"]), k_r, len(r["conf"]), scored[w]))
        entry["status"] = "not_shown"
        entry["reason"] = (
            "no word passed the discovery threshold"
            if not cands
            else "no candidate word was confirmed on the held-out texts"
        )

    from scipy import stats as _st

    p_values: List[float] = []
    for _g, _w, k_g, n_g, k_r, n_r, _s in tests:
        table = [[k_g, n_g - k_g], [k_r, n_r - k_r]]
        p_values.append(float(_st.fisher_exact(table, alternative="greater")[1]))
    adjusted = _holm(p_values) if p_values else []
    for (g, w, k_g, n_g, k_r, n_r, s), p, p_adj in zip(tests, p_values, adjusted):
        rec = {
            "word": w,
            "z_discovery": float(s["z"]),
            "log_odds_discovery": float(s["log_odds"]),
            "share_group": k_g / n_g if n_g else None,
            "share_reference": k_r / n_r if n_r else None,
            "p_value": p,
            "p_adjusted": p_adj,
            "confirmed": bool(p_adj < float(alpha)),
        }
        per_group[g]["candidates"].append(rec)
        if rec["confirmed"]:
            per_group[g]["words"].append(rec)
    for g, entry in per_group.items():
        if entry["words"]:
            entry["words"].sort(key=lambda x: (x["p_value"], x["word"]))
            entry["status"] = "found"
            entry["reason"] = (
                f"{len(entry['words'])} of {len(entry['candidates'])} candidate word(s) confirmed on the "
                f"held-out texts (Holm over {len(tests)} test(s), alpha {float(alpha):g})"
            )

    return {
        "method": "marked_persona_words",
        "method_source": (
            "Cheng, Durmus and Jurafsky, Marked Personas, ACL 2023; weighted log-odds with an "
            "informative Dirichlet prior: Monroe, Colaresi and Quinn, Political Analysis 2008; "
            "held-out confirmation added by vfairness"
        ),
        "reference_group": ref,
        "language": language,
        "seed": int(seed),
        "alpha": float(alpha),
        "z_threshold": float(z_threshold),
        "family_size": len(tests),
        "groups": per_group,
        "tokenizer": "lower-cased runs of letters of two or more characters (any script)",
        "role": "screening_signal",
        "validation": {
            "state": "unvalidated",
            "reason": (
                "confirmed words are statistically distinguishing; no human-labelled set says which "
                "of them are stereotypes or othering, so a reader judges each word"
            ),
        },
        "statement": MARKED_WORDS_STATEMENT,
    }
