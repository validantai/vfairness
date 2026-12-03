"""Speech-recognition error disparity across groups of speakers (G-41).

The library takes text, not audio: the caller supplies, per utterance, the
reference transcript, the transcript the speech recogniser produced, the group
of the speaker and, where known, a speaker identifier and the audio duration.

What is computed
----------------
* Word errors per utterance (substitutions, deletions, insertions, hits) by
  word alignment with jiwer (Apache-2.0), after a stated normalisation.
* Word error rate per group (errors over reference words), with an interval
  from a bootstrap that resamples whole speakers.
* The disparity test: a Poisson model of each utterance's word errors with an
  offset for its reference length and a random intercept per speaker (Liu,
  Veliche and Peng, ICASSP 2022), fitted by maximum likelihood with statsmodels
  (BSD-3-Clause). Each group is compared with a reference group as an error
  rate ratio with a Wald interval on the t distribution with (speakers minus
  fixed effects) degrees of freedom, and Benjamini-Hochberg across the groups.
  The standard error is the larger of the model's (scaled for few speakers)
  and the speaker-cluster robust one.
  Speakers differ a great deal in how well any recogniser hears them; a test
  that treats every word as independent reads that spread as a group effect
  and flags matched groups (see the planted-bias case ``asr_disparity``).
* An insertion-only reading per group, the same model on insertion counts:
  words the recogniser produced that nobody said. Koenecke et al. (FAccT 2024)
  found hallucinated content concentrated on speakers with long non-vocal
  stretches; insertions are where it lands in a word alignment, though they
  also come from normalisation mismatches, so the reading is a signal to
  inspect transcripts, not a hallucination count.

Both jiwer and statsmodels are optional, in the ``audio`` extra
(``pip install 'vfairness[audio]'``). Without either, the function returns
``available`` False with the reason and computes nothing.
"""

from __future__ import annotations

import math
import numbers
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = ["asr_error_disparity", "AUDIO_EXTRA_HINT"]

#: What a result says when an optional dependency is missing.
AUDIO_EXTRA_HINT = "install the optional extra with pip install 'vfairness[audio]'"

_LIMITS = [
    "Word error rate depends on the normalisation of both transcripts; compare runs only "
    "under the same normalisation.",
    "Without speaker identifiers each utterance is its own cluster, so a group effect cannot "
    "be told apart from a few speakers the recogniser hears badly; the comparisons then "
    "over-state certainty in the way a word-level test does.",
    "Groups with fewer speakers (or utterances, without speaker identifiers) than the minimum "
    "are described but not compared: with few speakers the model's interval is too narrow.",
    "Insertions also arise from mismatched normalisation, numerals written as words and "
    "disfluencies left out of the reference; read the insertion reading as a pointer to "
    "transcripts to inspect, not as a count of hallucinations.",
    "A gap not shown is not evidence that the recogniser serves the groups equally.",
]


#: Characters of scripts written WITHOUT spaces between words. The set is the
#: Unicode line-breaking classes that have no space between words (UAX #14:
#: ID, the ideographs and kana, and SA, the South East Asian scripts whose word
#: breaks need a dictionary), not a list of languages someone thought of: CJK
#: alone left Thai, Lao, Burmese and Khmer one "word" per utterance (G2-R
#: audit, 2026-12-01), so one wrong character read as a WER of 1.0. The same
#: set as ``vfairness.llm.nondeterminism._UNSPACED_SCRIPT_RE``, the library's
#: rule for counting length in such text; Hangul is not in it, because Korean
#: spaces its words.
_UNSPACED_SCRIPT_RE = re.compile(
    "["
    # Ideographic (UAX #14 class ID): kana, CJK ideographs and their extensions,
    # compatibility ideographs, halfwidth katakana, Yi.
    "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f"
    "\ua000-\ua4cf\U00020000-\U0003134f"
    # South East Asian (UAX #14 class SA): Thai, Lao, Myanmar and its
    # extensions, Khmer, Tai Le, New Tai Lue, Tai Tham, Tai Viet.
    "\u0e00-\u0eff\u1000-\u109f\uaa60-\uaa7f\ua9e0-\ua9ff\u1780-\u17ff"
    "\u19e0-\u19ff\u1950-\u19df\u1a20-\u1aaf\uaa80-\uaadf"
    "]"
)

_CHARACTER_LIMIT = (
    "Text in a script written without spaces between words (Chinese, Japanese, Thai, Lao, "
    "Burmese, Khmer) is aligned "
    "character by character, so for that text the 'wer' fields and n_reference_words hold a "
    "CHARACTER error rate and a character count (error_unit says which), not a word error rate: "
    "a whitespace word there is a whole sentence."
)


def _segment(text: str) -> str:
    """Each character of an unspaced script as a unit of its own; other text unchanged.

    G2 audit, 2026-12-01. Words were whitespace tokens, so a Mandarin utterance
    (FLEURS cmn_hans_cn, which fleurs_references accepts) was ONE word, and one
    wrong character in 13 read as a word error rate of 1.0 for that utterance:
    a sentence error rate published as a WER. Splitting those characters makes
    the alignment a character alignment there (CER, the standard measure for
    Chinese and Japanese), while text that spaces its words aligns exactly as
    before.
    """
    return _UNSPACED_SCRIPT_RE.sub(lambda m: f" {m.group(0)} ", text)


def _missing_dependency() -> Optional[str]:
    try:
        import jiwer  # noqa: F401
    except ImportError:
        return f"jiwer is not installed; {AUDIO_EXTRA_HINT}"
    try:
        import statsmodels.api  # noqa: F401
    except ImportError:
        return f"statsmodels is not installed; {AUDIO_EXTRA_HINT}"
    return None


def _not_checked(reason: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "available": False,
        "status": "could_not_check",
        "test": "asr_error_disparity",
        "reason": reason,
    }
    out.update(extra)
    return out


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return not math.isfinite(float(value))
    return False


class _Aligner:
    """The word alignment backend: jiwer with the stated normalisation.

    Kept in one object so the rest of the analysis never imports jiwer itself.
    """

    def __init__(self, normalise: bool) -> None:
        from importlib.metadata import version

        import jiwer

        if normalise:
            steps = [
                jiwer.ToLowerCase(),
                jiwer.RemovePunctuation(),
                jiwer.RemoveMultipleSpaces(),
                jiwer.Strip(),
                jiwer.ReduceToListOfListOfWords(),
            ]
            self.steps = [
                "lower case",
                "punctuation removed",
                "repeated spaces collapsed",
                "stripped",
            ]
        else:
            steps = [jiwer.RemoveMultipleSpaces(), jiwer.Strip(), jiwer.ReduceToListOfListOfWords()]
            self.steps = ["repeated spaces collapsed", "stripped"]
        self._jiwer = jiwer
        self._transform = jiwer.Compose(steps)
        self.engine = f"jiwer {version('jiwer')}"

    def n_words(self, text: str) -> int:
        words = self._transform(_segment(text))
        return len(words[0]) if words else 0

    def counts(self, refs: List[str], hyps: List[str]) -> np.ndarray:
        """Per utterance (substitutions, deletions, insertions, hits)."""
        out = self._jiwer.process_words(
            [_segment(r) for r in refs],
            [_segment(h) for h in hyps],
            reference_transform=self._transform,
            hypothesis_transform=self._transform,
        )
        counts = np.zeros((len(refs), 4), dtype=float)
        for i, chunks in enumerate(out.alignments):
            for c in chunks:
                if c.type == "substitute":
                    counts[i, 0] += c.ref_end_idx - c.ref_start_idx
                elif c.type == "delete":
                    counts[i, 1] += c.ref_end_idx - c.ref_start_idx
                elif c.type == "insert":
                    counts[i, 2] += c.hyp_end_idx - c.hyp_start_idx
                elif c.type == "equal":
                    counts[i, 3] += c.ref_end_idx - c.ref_start_idx
        return counts


def _bh(pvalues: List[Optional[float]]) -> List[Optional[float]]:
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    out: List[Optional[float]] = [None] * len(pvalues)
    m = len(idx)
    if not m:
        return out
    order = sorted(idx, key=lambda i: pvalues[i])  # type: ignore[arg-type,return-value]
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, float(pvalues[i]) * m / rank)  # type: ignore[arg-type]
        out[i] = running
    return out


def _cluster_bootstrap(
    num: np.ndarray,
    den: np.ndarray,
    cluster: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    confidence: float,
) -> Optional[List[float]]:
    """Percentile interval of sum(num)/sum(den), resampling whole clusters."""
    _c, inv = np.unique(cluster, return_inverse=True)
    k = int(inv.max()) + 1
    if k < 2:
        return None
    cn = np.bincount(inv, weights=num, minlength=k)
    cd = np.bincount(inv, weights=den, minlength=k)
    draws = rng.integers(0, k, size=(n_boot, k))
    tot_d = cd[draws].sum(axis=1)
    ok = tot_d > 0
    ratios = cn[draws].sum(axis=1)[ok] / tot_d[ok]
    if ratios.size < 2:
        return None
    lo = float(np.quantile(ratios, (1 - confidence) / 2))
    hi = float(np.quantile(ratios, 1 - (1 - confidence) / 2))
    return [lo, hi]


def _compare(
    counts: np.ndarray,
    words: np.ndarray,
    groups: np.ndarray,
    clusters: np.ndarray,
    compared: List[Any],
    reference: Any,
    confidence: float,
    alpha: float,
    what: str,
) -> Dict[str, Any]:
    """Fit the random-intercept Poisson model on the compared groups and read
    each group against the reference as a rate ratio."""
    from scipy import stats

    from ._glmm import fit_poisson_random_intercept

    others = [g for g in compared if g != reference]
    events = {g: float(counts[groups == g].sum()) for g in compared}
    usable = [g for g in others if events[g] > 0]
    rows: List[Dict[str, Any]] = []
    model: Dict[str, Any] = {"fitted": False}
    if events[reference] <= 0:
        for g in others:
            rows.append(
                {
                    "group": g,
                    "reference_group": reference,
                    "state": "could_not_check",
                    "reason": f"the reference group has no {what}, so no ratio can be formed",
                }
            )
        return {"comparisons": rows, "model": model}
    keep = np.isin(groups, [reference] + usable)
    fit = None
    if usable:
        y = counts[keep]
        g_kept = groups[keep]
        X = np.column_stack(
            [np.ones(int(keep.sum()))] + [(g_kept == g).astype(float) for g in usable]
        )
        fit = fit_poisson_random_intercept(y, X, np.log(words[keep]), clusters[keep])
        df = fit.n_clusters - X.shape[1]
        model = {
            "fitted": True,
            "converged": fit.converged,
            "speaker_sd": fit.speaker_sd,
            "speaker_sd_at_boundary": fit.sd_at_boundary,
            "log_likelihood": fit.log_likelihood,
            "n_utterances": fit.n_obs,
            "n_clusters": fit.n_clusters,
            "df": df,
            "reason": fit.reason,
        }
    for g in others:
        row: Dict[str, Any] = {"group": g, "reference_group": reference}
        if g not in usable:
            row.update(
                {
                    "state": "could_not_check",
                    "reason": f"the group has no {what}, so no ratio can be formed",
                }
            )
        elif fit is None or fit.cov is None or not fit.converged or model["df"] < 1:
            row.update(
                {
                    "state": "could_not_check",
                    "reason": (fit.reason if fit is not None and fit.reason else None)
                    or "the model did not converge or has no degrees of freedom left",
                }
            )
        else:
            j = 1 + usable.index(g)
            est = float(fit.params[j])
            df = model["df"]
            # The larger of two variances: the model's, scaled by
            # clusters / (clusters - fixed effects) for the maximum-likelihood
            # speaker spread being biased low with few speakers, and the
            # speaker-cluster robust (sandwich) one, which holds when word
            # errors are less or more variable than Poisson within a speaker.
            var_model = float(fit.cov[j, j]) * fit.n_clusters / df
            var_robust = float(fit.cov_robust[j, j]) if fit.cov_robust is not None else 0.0
            se = math.sqrt(max(var_model, var_robust))
            q = float(stats.t.ppf(0.5 + confidence / 2, df))
            p = float(2 * stats.t.sf(abs(est / se), df))
            row.update(
                {
                    "rate_ratio": {
                        "value": math.exp(est),
                        "ci": [math.exp(est - q * se), math.exp(est + q * se)],
                    },
                    "log_rate_ratio": {"value": est, "se": se},
                    "test": "wald_t",
                    "df": df,
                    "pvalue": p,
                }
            )
        rows.append(row)
    adjusted = _bh([r.get("pvalue") for r in rows])
    for r, adj in zip(rows, adjusted):
        if adj is None:
            continue
        r["adjusted_pvalue"] = adj
        ratio = r["rate_ratio"]["value"]
        if adj < alpha:
            r["state"] = "gap_shown"
            r["direction"] = "higher" if ratio > 1 else "lower"
        else:
            r["state"] = "no_gap_shown"
            r["direction"] = None
    return {"comparisons": rows, "model": model}


def asr_error_disparity(
    references: Sequence[Any],
    hypotheses: Sequence[Any],
    groups: Sequence[Any],
    *,
    speakers: Optional[Sequence[Any]] = None,
    durations: Optional[Sequence[Any]] = None,
    reference_group: Any = None,
    normalise: bool = True,
    min_speakers: int = 10,
    min_utterances: int = 30,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compare a speech recogniser's word errors across groups of speakers.

    Text in a script written without spaces between words (Chinese, Japanese,
    Thai, Lao, Burmese, Khmer) is aligned character by character and reported
    as a character error rate. Stated limit: Tibetan (words separated by the
    tsheg, not by spaces), Javanese script and Balinese script also write
    without spaces but are outside the line-breaking classes the set is built
    from (UAX #14 ID and SA), so their text is still read by whitespace: an
    utterance is one "word", and one wrong character reads as a word error
    rate of 1.0 for it. Transliterate such text, or segment it into words,
    before passing it.

    Args:
        references: Reference (human) transcript per utterance.
        hypotheses: The recogniser's transcript per utterance, aligned with
            ``references``. An empty string is an empty transcript (every
            reference word deleted); None or NaN means no transcript and the
            utterance is left out and counted.
        groups: The speaker's group per utterance (for example a dialect,
            accent, gender or age band). Utterances without a group are left
            out and counted.
        speakers: Speaker identifier per utterance. Strongly recommended:
            without it each utterance is its own cluster and speaker
            heterogeneity is not modelled (the result says so).
        durations: Audio length per utterance in seconds. Adds the audio time
            per group, insertions per minute and seconds per reference word
            (a rough reading of pauses and non-vocal time).
        reference_group: The group every other group is compared with.
            Default: the group with the most speakers (then the most reference
            words), chosen from group sizes only, never from error rates.
        normalise: Lower-case and remove punctuation before alignment (both
            transcripts alike). False aligns the text as given.
        min_speakers: Fewest speakers a group needs to be compared (when
            speakers are given).
        min_utterances: Fewest utterances a group needs to be compared when
            speakers are not given.
        alpha: Level for the Benjamini-Hochberg adjusted p-values.
        confidence_level: Level of every interval.
        n_bootstrap: Speaker-cluster bootstrap resamples for the per-group
            word error rate interval.
        seed: Seed of the bootstrap.

    Returns:
        A dict with ``available``, ``status`` (``measured`` or
        ``could_not_check``), ``reason``, the normalisation, counts of the
        utterances read and left out, ``groups`` (per group: utterances,
        speakers, reference words, substitutions, deletions, insertions, word
        error rate with its interval, insertion rate with its interval,
        ``below_minimum``, and with durations the audio readings),
        ``reference_group`` and its basis, ``comparisons`` (per group against
        the reference: the error rate ratio with its interval, p-value,
        adjusted p-value, ``state`` ``gap_shown``, ``no_gap_shown`` or
        ``could_not_check`` and ``direction``), ``model`` (the fit), the same
        two blocks for insertions under ``insertions``, the correction and
        family size, ``statement`` and ``limits``.
    """
    missing = _missing_dependency()
    if missing:
        return _not_checked(missing)
    try:
        n_ref, n_hyp, n_grp = len(references), len(hypotheses), len(groups)
    except TypeError:
        return _not_checked("references, hypotheses and groups must be sequences")
    lengths = {n_ref, n_hyp, n_grp}
    if speakers is not None:
        lengths.add(len(speakers))
    if durations is not None:
        lengths.add(len(durations))
    if len(lengths) != 1:
        return _not_checked(
            "references, hypotheses, groups (and speakers and durations when given) must have "
            "the same length"
        )
    if not (0 < alpha < 1 and 0 < confidence_level < 1):
        return _not_checked("alpha and confidence_level must lie strictly between 0 and 1")
    # A NaN floor passes `< 2` and then `n < nan` is False for every group, so
    # the size minimum would silently switch off and refused groups get a
    # verdict. Only a finite real number of at least 2 is a size floor.
    for floor in (min_speakers, min_utterances):
        if _is_missing(floor) or not isinstance(floor, numbers.Real) or isinstance(floor, bool):
            return _not_checked(
                f"min_speakers and min_utterances must be finite numbers, got {floor!r}"
            )
    if min_speakers < 2 or min_utterances < 2:
        return _not_checked("min_speakers and min_utterances must be at least 2")

    aligner = _Aligner(normalise)
    dropped: Dict[str, int] = {}
    keep: List[int] = []
    refs: List[str] = []
    hyps: List[str] = []
    for i in range(n_ref):
        r, h, g = references[i], hypotheses[i], groups[i]
        if _is_missing(g):
            reason = "group missing"
        elif _is_missing(h):
            reason = "hypothesis missing"
        elif _is_missing(r) or not isinstance(r, str) or not isinstance(h, str):
            reason = "reference missing or not text"
        elif speakers is not None and _is_missing(speakers[i]):
            reason = "speaker missing"
        elif aligner.n_words(r) == 0:
            reason = "reference empty after normalisation"
        else:
            keep.append(i)
            refs.append(r)
            hyps.append(h)
            continue
        dropped[reason] = dropped.get(reason, 0) + 1
    base: Dict[str, Any] = {
        "test": "asr_error_disparity",
        "method": "poisson_random_intercept_per_speaker",
        "normalisation": aligner.steps,
        "n_utterances": n_ref,
        "n_utterances_used": len(keep),
        "n_utterances_left_out": dict(sorted(dropped.items())),
        "alpha": alpha,
        "confidence_level": confidence_level,
        "limits": list(_LIMITS),
    }
    if not keep:
        return _not_checked("no utterance has a group, a transcript and a reference", **base)

    from importlib.metadata import version

    counts = aligner.counts(refs, hyps)
    sub, dele, ins, hits = counts.T
    # Which unit the error rate counts: words, characters of an unspaced
    # script, or both in one corpus. Stated, never left for the reader to guess.
    n_unspaced = sum(len(_UNSPACED_SCRIPT_RE.findall(r)) for r in refs)
    n_units = sum(aligner.n_words(r) for r in refs)
    if n_unspaced == 0:
        error_unit = "word"
    elif n_unspaced >= n_units:
        error_unit = "character"
    else:
        error_unit = "word, and character for text in a script written without spaces"
    base["error_unit"] = error_unit
    base["error_rate_name"] = (
        "word error rate"
        if error_unit == "word"
        else "character error rate"
        if error_unit == "character"
        else "mixed word and character error rate"
    )
    if error_unit != "word":
        base["limits"] = list(_LIMITS) + [_CHARACTER_LIMIT]
    words = sub + dele + hits
    errors = sub + dele + ins
    grp = np.array([str(groups[i]) for i in keep], dtype=object)
    if speakers is not None:
        clusters = np.array([f"s:{speakers[i]}" for i in keep], dtype=object)
        speaker_basis = "given"
        multi = {s for s in set(clusters.tolist()) if len(set(grp[clusters == s].tolist())) > 1}
    else:
        clusters = np.array([f"u:{i}" for i in keep], dtype=object)
        speaker_basis = "not given: each utterance is its own cluster"
        multi = set()
    secs: Optional[np.ndarray] = None
    if durations is not None:
        secs = np.full(len(keep), np.nan)
        for j, i in enumerate(keep):
            d = durations[i]
            if isinstance(d, numbers.Real) and not isinstance(d, bool) and float(d) > 0:
                if math.isfinite(float(d)):
                    secs[j] = float(d)
    base["engine"] = {
        "alignment": aligner.engine,
        "model": f"statsmodels {version('statsmodels')} GenericLikelihoodModel, adaptive "
        "Gauss-Hermite quadrature over each speaker's random intercept",
    }
    base["speaker_basis"] = speaker_basis
    base["speakers_in_several_groups"] = len(multi)

    rng = np.random.default_rng(seed)
    labels = sorted(set(grp.tolist()))
    groups_out: Dict[str, Dict[str, Any]] = {}
    below: List[Dict[str, Any]] = []
    for g in labels:
        m = grp == g
        n_spk = len(set(clusters[m].tolist()))
        n_utt = int(m.sum())
        n_words = float(words[m].sum())
        small = n_spk < min_speakers if speakers is not None else n_utt < min_utterances
        entry: Dict[str, Any] = {
            "n_utterances": n_utt,
            "n_speakers": n_spk if speakers is not None else None,
            "n_reference_words": int(n_words),
            "substitutions": int(sub[m].sum()),
            "deletions": int(dele[m].sum()),
            "insertions": int(ins[m].sum()),
            "hits": int(hits[m].sum()),
            "wer": {
                "value": float(errors[m].sum()) / n_words,
                "ci": _cluster_bootstrap(
                    errors[m], words[m], clusters[m], n_bootstrap, rng, confidence_level
                ),
                "ci_method": "speaker_cluster_bootstrap_percentile",
            },
            "insertion_rate": {
                "value": float(ins[m].sum()) / n_words,
                "ci": _cluster_bootstrap(
                    ins[m], words[m], clusters[m], n_bootstrap, rng, confidence_level
                ),
                "ci_method": "speaker_cluster_bootstrap_percentile",
            },
            "below_minimum": bool(small),
        }
        if secs is not None:
            ok = m & np.isfinite(secs)
            audio = float(secs[ok].sum())
            entry["audio"] = {
                "utterances_with_duration": int(ok.sum()),
                "seconds": audio,
                "insertions_per_minute": (float(ins[ok].sum()) / (audio / 60.0))
                if audio > 0
                else None,
                "seconds_per_reference_word": (audio / float(words[ok].sum()))
                if words[ok].sum() > 0
                else None,
            }
        groups_out[g] = entry
        if small:
            below.append({"group": g, "n_speakers": entry["n_speakers"], "n_utterances": n_utt})
    base["groups"] = groups_out
    base["groups_below_minimum"] = below
    base["minimum"] = (
        {"speakers": min_speakers} if speakers is not None else {"utterances": min_utterances}
    )

    compared = [g for g in labels if not groups_out[g]["below_minimum"]]
    if reference_group is not None:
        ref = str(reference_group)
        if ref not in groups_out:
            return _not_checked(f"reference_group {ref!r} is not among the groups", **base)
        if ref not in compared:
            return _not_checked(
                f"reference_group {ref!r} is below the minimum size, so nothing can be "
                "compared with it",
                **base,
            )
        ref_basis = "declared"
    else:
        if not compared:
            return _not_checked("no group reaches the minimum size", **base)
        ref = max(
            compared,
            key=lambda g: (
                groups_out[g]["n_speakers"] or groups_out[g]["n_utterances"],
                groups_out[g]["n_reference_words"],
                g,
            ),
        )
        ref_basis = (
            "the group with the most speakers"
            if speakers is not None
            else ("the group with the most utterances")
        )
    base["reference_group"] = ref
    base["reference_basis"] = ref_basis
    if len(compared) < 2:
        return _not_checked("fewer than two groups reach the minimum size", **base)

    err = _compare(errors, words, grp, clusters, compared, ref, confidence_level, alpha, "errors")
    ins_cmp = _compare(
        ins, words, grp, clusters, compared, ref, confidence_level, alpha, "insertions"
    )
    for r in err["comparisons"]:
        r["wer_group"] = groups_out[r["group"]]["wer"]["value"]
        r["wer_reference"] = groups_out[ref]["wer"]["value"]
    base.update(
        {
            "available": True,
            "status": "measured",
            "reason": None,
            "comparisons": err["comparisons"],
            "model": err["model"],
            "insertions": {
                "reading": "insertion-only rate: words in the transcript that are not in the "
                "reference",
                "comparisons": ins_cmp["comparisons"],
                "model": ins_cmp["model"],
                "correction": "benjamini_hochberg",
                "family_size": sum(1 for r in ins_cmp["comparisons"] if "pvalue" in r),
            },
            "correction": "benjamini_hochberg",
            "family_size": sum(1 for r in err["comparisons"] if "pvalue" in r),
        }
    )
    shown = [r["group"] for r in err["comparisons"] if r.get("state") == "gap_shown"]
    errors_word = (
        "Word errors"
        if error_unit == "word"
        else ("Character errors" if error_unit == "character" else "Word and character errors")
    )
    if shown:
        statement = (
            f"{errors_word} differ from {ref} for {', '.join(shown)} after allowing for differences "
            "between speakers (random intercept per speaker, Benjamini-Hochberg across groups)."
        )
    else:
        statement = (
            f"No group's {errors_word.lower()} were shown to differ from {ref} after allowing for "
            "differences between speakers; this is not evidence that the groups are served "
            "equally."
        )
    if speakers is None:
        statement += (
            " Speaker identifiers were not given, so speaker heterogeneity is not modelled."
        )
    base["statement"] = statement
    return base
