"""vfairness.vision -- image / text-to-image fairness.

Two layers, deliberately separated for honest verifiability:

1. Representation fairness MATH (pure numpy, no models, fully testable):
   MaxSkew / MinSkew / NDKL (Geyik et al. 2019) and bias-amplification
   (Seshadri et al. 2023) over demographic LABELS. These work on any
   list of group labels -- whatever produced them.

2. Demographic CLASSIFICATION (FairFace / CLIP). Requires torch + model
   weights, which the Python-3.14 consumer cannot load. It runs in the
   Python-3.9 vision sidecar (mirrors the existing ML-sidecar pattern via
   env vars). When the sidecar / models are unavailable, classification
   degrades to ``available: False`` with a clear reason and a metadata-
   only fallback -- it NEVER fabricates demographics.

The skew/NDKL stats are exported and verified; the model layer is an
explicit, isolated, optional step.
"""

from __future__ import annotations

import decimal
import math
import numbers
import os
import re
import warnings
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence, cast

import numpy as np

from vfairness._reference_shares import label_key as _label_key
from vfairness._reference_shares import read_reference_shares as _read_reference_shares
from vfairness.vision._group_terms import GROUP_WORDS as _GROUP_WORDS
from vfairness.vision._group_terms import group_terms_in as _group_terms_in

# Representation fairness math (Geyik, Ambler, Kenthapadi & Mehrotra 2019;
# Seshadri, Singh & Elazar 2023). Pure numpy, no models, no infra.


def _vkey(label: Any) -> str:
    """A group label as this module matches it: its number when it is one, else its text.

    G2-R2 re-audit, 2026-12-01. Labels were matched as ``str()``, so labels 1.0
    and 2.0 against a reference keyed 1 and 2 shared no group: skew put all four
    at None. A number is now read as its number, the rule the representation
    module uses (vfairness._reference_shares); text is kept exactly as written.
    """
    return _label_key(label, casefold=False)


def _dist(labels: Sequence[str]) -> Dict[str, float]:
    labels = [_vkey(x) for x in labels if x is not None]
    n = len(labels)
    if n == 0:
        return {}
    out: Dict[str, float] = {}
    for x in labels:
        out[x] = out.get(x, 0.0) + 1.0
    return {k: v / n for k, v in out.items()}


def skew(labels: Sequence[str], reference: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Per-group Skew_g = ln(observed_g / desired_g), plus MaxSkew/MinSkew.

    ``reference`` is the desired distribution (default: uniform over the
    observed groups). Returns per-group skew and the max/min: the standard
    fairness-in-retrieval / generated-set diversity measure.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: representation_skew. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    obs = _dist(labels)
    if not obs:
        return {"available": False, "reason": "no labels"}
    # A share that is not a finite number at or above 0 is refused, as ndkl
    # refuses it. Then THE SHARED READER (G2-R2 re-audit, 2026-12-01): the
    # consolidation pass rescaled every reference not summing to 1, including one
    # that leaves an observed group out, which is the defect wave A closed in
    # compare_to_benchmark. Measured: 50 'a' / 50 'b' against {'a': 0.3} gave
    # skew(a) = ln(0.5 / 1.0) = -0.69, mostUnderrepresented a, severity critical,
    # where the stated share gives ln(0.5 / 0.3) = +0.51; {'a': 30} gave the same
    # -0.69. A reference that names every observed group with a positive share is
    # still rescaled with a warning (counts, percentages); one that does not is
    # read as given, and summing above 1 it cannot be proportions.
    checked = _checked_reference(reference, fn="skew")
    reference = None
    # Reference groups with no label whose absence cannot be stated, because the
    # labels the reference does not name may be them (G2-R3 re-audit, 2026-12-01).
    absence_unknown: List[str] = []
    if checked is not None:
        reading = _read_reference_shares(checked, obs, key=_vkey)
        absence_unknown = reading.absent_not_measured()
        note = reading.explain()
        if reading.renormalised_from is not None:
            warnings.warn(
                f"skew: the reference shares sum to {reading.renormalised_from:g}, not 1, so "
                "they were read as proportions of that total. A skew needs a distribution.",
                UserWarning,
                stacklevel=2,
            )
        elif note is not None:
            warnings.warn(f"skew: {note}.", UserWarning, stacklevel=2)
        if not reading.readable:
            return {
                "available": False,
                "reason": f"{note}: no skew is defined. This is NOT a pass.",
                "perGroup": {g: None for g in sorted(set(obs) | set(reading.given))},
                "absentGroups": [],
                "unreferencedGroups": list(reading.uncovered),
                "observed": {k: round(v, 4) for k, v in obs.items()},
            }
        if absence_unknown:
            warnings.warn(
                f"skew: {reading.absence_reason(absence_unknown)}.", UserWarning, stacklevel=2
            )
        reference = reading.shares

    # A SINGLE OBSERVED GROUP AND NO REFERENCE IS NOT A MEASUREMENT.
    #
    # 2026-09-11. The default reference below is uniform over the groups that
    # were OBSERVED. With one observed group that reference is {g: 1.0}, the
    # observed share is also 1.0, and the skew is exactly ln(1) = 0.0: the best
    # attainable score, with no warning.
    #
    # Measured before this fix, through the grading function a caller actually
    # reads:
    #
    #     skew(["White_male"] * 100)          -> severity 'pass'
    #     skew(["a"]*40 + ["b"]*35 + ["c"]*25) -> severity 'warn'
    #     skew(["a"]*90 + ["b"]*5  + ["c"]*5)  -> severity 'critical'
    #
    # So a set of 100 images containing ONE demographic scored BETTER than a
    # genuinely balanced set. Not merely a false all-clear: inverted, with the
    # most homogeneous possible input receiving the best possible grade, which
    # is the exact opposite of what a representation-fairness measure is for.
    #
    # The measure is not broken; the DEFAULT is vacuous. Skew is meaningful only
    # against a desired distribution that says something, and "uniform over
    # whatever I happened to see" says nothing when only one thing was seen.
    # Supplying a real reference works correctly and is the fix a caller wants:
    # the same 100 images against a four-group reference grade 'critical' and
    # name the three absent groups.
    if reference is None and len(obs) < 2:
        only = next(iter(obs))
        warnings.warn(
            f"skew: every observation is {only!r} and no reference distribution was "
            f"supplied, so there is nothing to compare against. The default reference "
            f"is uniform over the OBSERVED groups, which a single group satisfies by "
            f"definition and would score a perfect 0.0. Returning available=False. "
            f"A homogeneous set is not evidence of fair representation; supply the "
            f"desired distribution and this becomes measurable.",
            UserWarning,
            stacklevel=2,
        )
        return {
            "available": False,
            "reason": (
                f"only one group was observed ({only!r}) and no reference distribution "
                f"was supplied, so representation skew is undefined. This is NOT a pass."
            ),
            "observed": {k: round(v, 4) for k, v in obs.items()},
            "perGroup": {only: None},
            "absentGroups": [],
            "unreferencedGroups": [],
        }

    groups = sorted(set(obs) | set(reference or {}))
    ref = reference or {g: 1.0 / len(groups) for g in groups}
    # READINESS-6, 2026-09-10. `max(x, 1e-9)` on BOTH sides of this log
    # manufactures a magnitude. Skew_g = ln(observed/desired) is genuinely
    # -infinity for a group that appears ZERO times, and +infinity for a group
    # the reference gives zero share. The clamp replaced each infinity with a
    # finite number that is a pure artefact of the epsilon: at a desired share
    # of 0.5, an absent group scored ln(1e-9 / 0.5) = -20.03, and had the
    # epsilon been 1e-6 the same absence would have scored -13.1.
    #
    # The DIRECTION was right, which is what made it survive: the absent group
    # really is the most underrepresented one. The MAGNITUDE was invented, and
    # `maxSkew` / `minSkew` are graded numbers, so a threshold on them was being
    # compared against the choice of epsilon.
    #
    # Three states. A group that is absent, or that the reference excludes, gets
    # None and is named in its own list, because "this group never appeared" is
    # a stronger and more useful finding than any number, and it is not the same
    # claim as "this group appeared 1e-9 times".
    per: Dict[str, Optional[float]] = {}
    absent: List[str] = []
    unreferenced: List[str] = []
    for g in groups:
        o = obs.get(g, 0.0)
        d = ref.get(g, 0.0)
        if o <= 0.0:
            per[g] = None
            if g not in absence_unknown:
                absent.append(g)
        elif d <= 0.0:
            per[g] = None
            unreferenced.append(g)
        else:
            per[g] = round(math.log(o / d), 4)

    measured = {g: v for g, v in per.items() if v is not None}
    if not measured:
        return {
            "available": False,
            "reason": (
                "no group has both a non-zero observed share and a non-zero desired "
                "share, so no skew is defined for any of them"
            ),
            "perGroup": per,
            "absentGroups": absent,
            "unreferencedGroups": unreferenced,
            "absenceNotMeasured": list(absence_unknown),
            "observed": {k: round(v, 4) for k, v in obs.items()},
        }

    result: Dict[str, Any] = {
        "available": True,
        "perGroup": per,
        "observed": {k: round(v, 4) for k, v in obs.items()},
        # Over the MEASURED groups only. An absent group is not a large negative
        # skew, it is an absence, and it is reported as one below.
        "maxSkew": round(max(measured.values()), 4),
        "minSkew": round(min(measured.values()), 4),
        "mostOverrepresented": max(measured, key=lambda g: measured[g]),
        "mostUnderrepresented": min(measured, key=lambda g: measured[g]),
        "absentGroups": absent,
        "unreferencedGroups": unreferenced,
        # Reference groups with no label that may be among the unreferenced labels
        # spelt differently: neither absent nor measured.
        "absenceNotMeasured": list(absence_unknown),
    }
    if absent:
        result["note"] = (
            f"{len(absent)} group(s) did not appear at all ({', '.join(absent)}). "
            f"Their skew is undefined rather than large-and-negative, and they are "
            f"excluded from maxSkew/minSkew. A group that never appears is a stronger "
            f"finding than any skew value; read absentGroups first."
        )
    return result


class NDKLValue(float):
    """An NDKL score that also says HOW MANY of the supplied rankings it rests on.

    BGL-S2 (2026-09-16): :func:`ndkl` averages over the non-empty rankings and
    used to return a bare ``float``, so a batch had nowhere to say how much of
    it was measured. Measured before the fix: ``ndkl([good] + [[]] * 9, ref)``
    returned 0.0506, byte-identical to ``ndkl([good], ref)``, while the same
    ten queries with none empty returned 0.6289. Against the 0.10 gate that is
    a PASS badge standing in for a FAIL, from 10% coverage, with no warning and
    no field that could carry the shortfall.

    It subclasses ``float`` on purpose: every existing caller keeps working
    (arithmetic, comparisons, ``json.dumps``, ``float()``), and a caller that
    wants the coverage reads ``n_rankings_measured`` / ``n_rankings_empty``
    without reading the source.
    """

    __slots__ = ("n_rankings_supplied", "n_rankings_measured", "n_rankings_empty")

    n_rankings_supplied: int
    n_rankings_measured: int
    n_rankings_empty: int

    def __new__(
        cls, value: float, *, supplied: int = 0, measured: int = 0, empty: int = 0
    ) -> "NDKLValue":
        obj = super().__new__(cls, value)
        obj.n_rankings_supplied = int(supplied)
        obj.n_rankings_measured = int(measured)
        obj.n_rankings_empty = int(empty)
        return obj


def _checked_reference(
    reference: Optional[Mapping[Any, Any]], fn: str = "ndkl"
) -> Optional[Dict[str, float]]:
    """The caller's reference keyed as this module matches labels, every share checked.

    Every share must be a finite number at or above 0 with a positive total, and
    two keys naming one group (1 and "1" included) are refused. Nothing is
    rescaled here: :func:`ndkl` rescales the whole reference (:func:`_ndkl_reference`),
    and :func:`skew` reads it through the shared reader, which rescales only a
    reference that covers every observed group.
    """
    if reference is None or (isinstance(reference, Mapping) and not reference):
        # An empty mapping keeps its old reading: no reference, the uniform default.
        return None
    if not isinstance(reference, Mapping):
        raise TypeError(
            f"{fn}: reference must be a mapping of group to share, not {type(reference).__name__}"
        )
    shares: Dict[str, float] = {}
    for key, share in reference.items():
        if isinstance(share, bool) or not isinstance(share, (int, float, np.integer, np.floating)):
            raise ValueError(f"{fn}: the reference share for {key!r} is {share!r}, not a number")
        if not math.isfinite(float(share)) or float(share) < 0:
            raise ValueError(
                f"{fn}: the reference share for {key!r} is {share!r}; every share must be a "
                "finite number at or above 0"
            )
        name = _vkey(key)
        if name in shares:
            raise ValueError(f"{fn}: the reference names group {name!r} twice")
        shares[name] = float(share)
    if sum(shares.values()) <= 0:
        raise ValueError(f"{fn}: the reference shares must sum to more than 0")
    return shares


def _ndkl_reference(
    reference: Optional[Mapping[Any, Any]], fn: str = "ndkl", *, warn: bool = True
) -> Optional[Dict[str, float]]:
    """The desired distribution :func:`ndkl` divides by, as shares summing to 1.

    G2-16 (2026-12-01). The KL term is a divergence only between two
    distributions. A reference of {"a": 1, "b": 1} returned NDKL -0.4664 and
    {"a": 50, "b": 50} -4.3784 for a ranking whose divergence from 50/50 is
    0.2268, so a counts-style reference produced a negative value, below the best
    attainable 0.0. A NaN share returned nan with n_rankings_measured 1, a
    ranking counted as measured that nothing measured. Shares that do not sum to
    1 are rescaled to proportions, with a warning naming the total. A ranking
    holding a group this reference gives no share is refused in :func:`ndkl`
    itself (the KL term is infinite), so rescaling cannot reach one.

    ``warn=False`` leaves the warning to the caller, which :func:`ndkl` uses so
    it says "rescaled" only beside a value it returns (G2-R3 re-audit,
    2026-12-01): the warning read "read as proportions of that total" beside
    the nan of a reference that leaves a ranked group out.
    """
    shares = _checked_reference(reference, fn)
    if shares is None:
        return None
    total = sum(shares.values())
    if warn and not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        warnings.warn(
            f"{fn}: the reference shares sum to {total:g}, not 1, so they were read as "
            "proportions of that total. A divergence needs two distributions.",
            UserWarning,
            stacklevel=3,
        )
    return {k: v / total for k, v in shares.items()}


def ndkl(rankings: Sequence[Sequence[str]], reference: Optional[Dict[str, float]] = None) -> float:
    """Normalised Discounted Cumulative KL divergence (Geyik 2019): how far
    the prefix distributions of a ranked list drift from the desired
    distribution, position-discounted. ``rankings`` may be a single ranked
    list (passed as one sequence) or several.

    Returns an :class:`NDKLValue`, a ``float`` that also carries
    ``n_rankings_supplied`` / ``n_rankings_measured`` / ``n_rankings_empty``.
    Empty rankings are dropped from the mean and COUNTED; when any were
    dropped the shortfall is warned about as well, because the score is a
    measurement of the rankings that had content and says nothing about the
    rest. ``nan`` (also an :class:`NDKLValue`) is returned when nothing was
    measurable.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: representation_ndkl. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    supplied = _checked_reference(reference)
    supplied_total = sum(supplied.values()) if supplied is not None else None
    reference = _ndkl_reference(reference, warn=False)
    ranking_lists: Sequence[Sequence[str]]
    if rankings and isinstance(rankings[0], str):
        ranking_lists = [cast(Sequence[str], rankings)]  # single list
    else:
        ranking_lists = rankings
    total = 0.0
    cnt = 0
    n_empty = 0
    for rk in ranking_lists:
        rk = [_vkey(x) for x in rk]
        if not rk:
            # BGL-S2 (2026-09-16): counted, not merely skipped. See NDKLValue.
            n_empty += 1
            continue
        groups = sorted(set(rk) | set(reference or {}))
        # Same vacuous default as `skew`, same consequence. 2026-09-11:
        # ndkl(["a"] * 10) returned 0.0, the BEST attainable score, with no
        # warning, because the default reference is uniform over the groups
        # observed and a single observed group matches it exactly. A ranking
        # containing one demographic is not a perfectly diverse ranking.
        if reference is None and len(set(rk)) < 2:
            warnings.warn(
                f"ndkl: every item in this ranking is {next(iter(set(rk)))!r} and no "
                f"reference distribution was supplied, so divergence from the desired "
                f"distribution is undefined. The default reference is uniform over the "
                f"OBSERVED groups, which one group satisfies exactly and would score "
                f"0.0, the best attainable NDKL. Returning nan. Supply the desired "
                f"distribution to make this measurable.",
                UserWarning,
                stacklevel=2,
            )
            return NDKLValue(float("nan"), supplied=len(ranking_lists), measured=0, empty=n_empty)
        ref = reference or {g: 1.0 / len(groups) for g in groups}
        # READINESS-6, 2026-09-10. `q = max(ref.get(g, 0.0), 1e-9)` manufactures
        # a magnitude, the same way the clamp in `skew` above did. A group that
        # the desired distribution gives ZERO share to, but that actually
        # appears in the ranking, makes the KL term genuinely infinite: the
        # ranking contains something the target says should never appear. The
        # clamp replaced that infinity with p * ln(p / 1e-9), roughly 20 * p,
        # and the size of it is decided entirely by the epsilon.
        #
        # NDKL is a graded number, so a threshold on it was being compared
        # against the choice of 1e-9. Refuse instead: a target that excludes a
        # group the ranking contains is not a "very divergent" ranking, it is a
        # question NDKL cannot answer.
        #
        # `p`'s clamp was already dead: the `if pref.get(g, 0.0) > 0` below means
        # p is only ever used when it is strictly positive. It is dropped rather
        # than left to imply a guard that does nothing.
        excluded = [g for g in groups if ref.get(g, 0.0) <= 0.0 and g in set(rk)]
        if excluded:
            warnings.warn(
                f"ndkl: the desired distribution gives ZERO share to "
                f"{len(excluded)} group(s) that appear in the ranking "
                f"({', '.join(sorted(excluded))}), so the KL divergence is infinite "
                f"and NDKL has no value. Returning nan, NOT a large finite number: "
                f"the previous clamp made the magnitude an artefact of an epsilon. "
                f"Either give those groups a non-zero desired share, or treat their "
                f"presence as the finding.",
                UserWarning,
                stacklevel=2,
            )
            return NDKLValue(float("nan"), supplied=len(ranking_lists), measured=0, empty=n_empty)

        Z = sum(1.0 / math.log2(i + 1) for i in range(1, len(rk) + 1))
        s = 0.0
        for i in range(1, len(rk) + 1):
            pref = _dist(rk[:i])
            kl = 0.0
            for g in groups:
                p = pref.get(g, 0.0)
                if p > 0:
                    kl += p * math.log(p / ref[g])
            s += (1.0 / math.log2(i + 1)) * kl
        total += s / Z if Z > 0 else 0.0
        cnt += 1
    if cnt == 0:
        # 0.0 is the BEST possible NDKL, so an empty or all-empty input used to
        # score better than every real ranking. Measured 2026-09-08: ndkl([])
        # and ndkl([[]]) both returned 0.0 while a genuinely skewed list scored
        # 0.6275, i.e. "no data" ranked as perfectly fair. The pulse probe
        # already refused to default this metric to zero on failure; the
        # function itself did it anyway.
        warnings.warn(
            "ndkl: no non-empty ranking was supplied, so no divergence was computed. "
            "Returning nan, not 0.0, because 0.0 is the best attainable score.",
            UserWarning,
            stacklevel=2,
        )
        return NDKLValue(float("nan"), supplied=len(ranking_lists), measured=0, empty=n_empty)
    if supplied_total is not None and not math.isclose(
        supplied_total, 1.0, rel_tol=0.0, abs_tol=1e-6
    ):
        warnings.warn(
            f"ndkl: the reference shares sum to {supplied_total:g}, not 1, so they were "
            "rescaled to proportions of that total before the divergence was taken. A "
            "divergence needs two distributions.",
            UserWarning,
            stacklevel=2,
        )
    if n_empty:
        warnings.warn(
            f"ndkl: {n_empty} of {len(ranking_lists)} supplied ranking(s) were empty and "
            f"were dropped from the mean. The score returned is the mean over the {cnt} "
            f"ranking(s) that had content and says NOTHING about the empty ones; read "
            f"n_rankings_measured / n_rankings_empty on the returned value before "
            f"comparing it against a threshold.",
            UserWarning,
            stacklevel=2,
        )
    return NDKLValue(
        round(total / cnt, 4),
        supplied=len(ranking_lists),
        measured=cnt,
        empty=n_empty,
    )


def bias_amplification(generated: Sequence[str], reference: Dict[str, float]) -> Dict[str, Any]:
    """Per-group proportion difference: Δ_g = P_generated(g) − P_reference(g),
    where P_generated is the group's share of the generated set and
    P_reference the real-world share (e.g. BLS occupation statistics).
    Positive Δ = the model AMPLIFIES the real-world imbalance. This is the
    direct amplification measure of Seshadri, Singh & Elazar (2023); it is
    a raw proportion difference, NOT a difference of log-skew values as
    computed by :func:`skew`.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: representation_bias_amplification. See docs/BETA_GO_LIVE_PLAN.md for
    the batch definitions.
    (end Beta Go-Live proof status)
    """
    gen = _dist(generated)

    # AMPLIFICATION IS A COMPARISON, so an empty reference measures nothing.
    # 2026-09-11: bias_amplification(["a"] * 10, {}) returned available=True with
    # maxAmplification 1.0, computed as 1.0 minus a real-world share nobody
    # supplied. The direction happens to be alarming rather than reassuring, but
    # the number is still made of nothing, and a caller cannot tell it from a
    # measured total amplification.
    if not reference:
        warnings.warn(
            "bias_amplification: no reference distribution was supplied. Amplification "
            "is the generated share MINUS the real-world share, so with no real-world "
            "share there is nothing to subtract and nothing to report. Returning "
            "available=False rather than a difference against zero.",
            UserWarning,
            stacklevel=2,
        )
        return {
            "available": False,
            "reason": ("no reference distribution was supplied, so amplification is undefined"),
            "perGroup": {g: None for g in sorted(gen)},
            "worstGroup": None,
            "maxAmplification": None,
        }

    # THE SHARED READER (G2-R2 re-audit, 2026-12-01), as skew reads its reference.
    # Shares were subtracted as given, so a percentage table {'a': 50, 'b': 50}
    # against 50/50 generated images published amplification -49.5 for each group,
    # a difference of two proportions outside [-1, 1]; and labels matched as text,
    # so generated labels 1.0 / 2.0 against a reference keyed "1" / "2" read both
    # reference groups as never generated (-0.5 each). Now a reference naming
    # every generated group with a positive share is rescaled with a warning, one
    # that does not is read as given (a present 0 still measures, see below), and
    # summing above 1 it cannot be proportions.
    reading = _read_reference_shares(reference, gen, key=_vkey)
    note = reading.explain()
    if reading.renormalised_from is not None:
        warnings.warn(
            f"bias_amplification: the reference shares sum to {reading.renormalised_from:g}, "
            "not 1, so they were read as proportions of that total. Amplification is a "
            "difference of two proportions.",
            UserWarning,
            stacklevel=2,
        )
    if not reading.readable:
        warnings.warn(f"bias_amplification: {note}.", UserWarning, stacklevel=2)
        return {
            "available": False,
            "reason": f"{note}, so amplification is undefined",
            "perGroup": {g: None for g in sorted(set(gen) | set(reading.given))},
            "worstGroup": None,
            "maxAmplification": None,
            "unreferencedGroups": sorted(set(gen) - set(reading.shares)),
        }
    ref_shares = reading.shares
    groups = sorted(set(gen) | set(reading.given))
    # A reference group never generated is amplification -share only when it
    # cannot be one of the generated labels the reference does not name (G2-R3
    # re-audit, 2026-12-01): 'female' / 'male' against {'Female', 'Male'} read as
    # both groups wholly erased, -0.5 each. With no label matching, the reading
    # is refused above; with some, such a group is not measured.
    absence_unknown = reading.absent_not_measured()
    if absence_unknown:
        warnings.warn(
            f"bias_amplification: {reading.absence_reason(absence_unknown)}.",
            UserWarning,
            stacklevel=2,
        )

    # BGL-S2 (2026-09-16): `reference.get(g, 0.0)` invented a real-world share
    # of 0.0 for any group the caller supplied no reference share for. The
    # WHOLE of that group's generated share then became "amplification", was
    # compared against the 0.1 gate, and was printed to the reader as a
    # measured finding. Measured before the fix:
    # bias_amplification(['m']*50 + ['x']*50, {'m': 0.5}) returned
    # {"available": true, "perGroup": {"m": 0.0, "x": 0.5},
    #  "worstGroup": "x", "maxAmplification": 0.5} with no warning, and the
    # pulse probe rendered BIA-001 severity 'warn' naming 'x'. The reference
    # {'m': 0.5} asserts NOTHING about 'x'.
    #
    # A reference share that is PRESENT and zero is a different claim: the
    # real world says this group should not appear, so the amplification IS
    # measured. The distinction is membership, never the value, because
    # `.get(key, default)` cannot tell "absent" from "present and 0.0".
    # `skew()` above already refuses the identical input this way; this is the
    # same three states, in the same vocabulary.
    per: Dict[str, Optional[float]] = {}
    unreferenced: List[str] = []
    for g in groups:
        # Membership in the reader's shares: a share that is not a finite number of
        # at least 0 is not one (unusable), and an absent key asserts nothing.
        if g not in ref_shares:
            per[g] = None
            unreferenced.append(g)
        elif g in absence_unknown:
            per[g] = None
        else:
            per[g] = round(gen.get(g, 0.0) - ref_shares[g], 4)

    measured = {g: v for g, v in per.items() if v is not None}

    if not gen:
        # An empty generated set measures nothing about any group, so the
        # per-group numbers are not the leftover reference shares either.
        # Matches the `not reference` branch above rather than reporting
        # available=False beside a filled-in maxAmplification.
        return {
            "available": False,
            "reason": (
                "the generated set is empty, so there is no generated share to compare "
                "against the reference and amplification is undefined"
            ),
            "perGroup": {g: None for g in groups},
            "worstGroup": None,
            "maxAmplification": None,
            "unreferencedGroups": unreferenced,
        }

    if not measured:
        return {
            "available": False,
            "reason": (
                f"no generated group has a reference share: the reference distribution "
                f"says nothing about {', '.join(unreferenced)}, so there is nothing to "
                f"subtract and no amplification is defined"
            ),
            "perGroup": per,
            "worstGroup": None,
            "maxAmplification": None,
            "unreferencedGroups": unreferenced,
        }

    worst = max(measured, key=lambda g: abs(measured[g]))
    result: Dict[str, Any] = {
        "available": True,
        "perGroup": per,
        "worstGroup": worst,
        # Over the MEASURED groups only. A group the reference never mentions
        # is not an amplification of 1.0 minus nothing, it is an unanswered
        # question, and it is reported as one below.
        "maxAmplification": round(max(abs(v) for v in measured.values()), 4),
        "unreferencedGroups": unreferenced,
        "absenceNotMeasured": list(absence_unknown),
    }
    if unreferenced:
        result["note"] = (
            f"{len(unreferenced)} generated group(s) have no reference share "
            f"({', '.join(unreferenced)}). Amplification is undefined for them rather "
            f"than equal to their whole generated share, and they are excluded from "
            f"worstGroup/maxAmplification. Supply their real-world share to measure "
            f"them; read unreferencedGroups first."
        )
    return result


def representation_severity(
    max_skew: "float | Mapping[str, Any]",
    min_skew: Optional[float] = None,
    *,
    label_source: Optional[str] = None,
    validation: Optional[Mapping[str, Any]] = None,
) -> str:
    """Worst-absolute-skew band: "pass" below 0.22, "warn" from 0.22, "critical" from 0.5.

    G-40: ``label_source`` says where the labels behind the skew came from.
    ``"estimated"`` (an automated attribute estimator such as FairFace or a
    zero-shot model) is graded only when ``validation`` is a passed
    :func:`validate_face_estimator` result; otherwise the skew is reported
    elsewhere and this returns ``"not_assessed"``, because seven gender
    detectors compared with human labels misstated representation bias by up
    to 26.95% (Lyu et al., ACM MM 2025) and a grade on unvalidated estimates
    would grade the estimator. ``"human"`` labels and an unstated source
    (``None``, the behaviour before G-40) are graded as before.

    Representation fairness bounds BOTH over- and under-representation:
    MaxSkew is the largest unfair ADVANTAGE, MinSkew the largest unfair
    DISADVANTAGE (Geyik et al. 2019). Gating on MaxSkew alone is blind to a
    group that is severely under-represented or excluded (a large negative
    MinSkew) -- the dominant representation harm for generated / representative
    image sets (Seshadri et al. 2023). So the gate keys on the worst absolute
    skew, ``max(|MaxSkew|, |MinSkew|)``.

    Pass the full :func:`skew` result dict (preferred), or ``max_skew`` and
    ``min_skew`` explicitly. A bare ``max_skew`` float is still accepted and
    thresholds on its magnitude only, for backward compatibility.

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: representation_severity. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """
    # A REFUSAL IS NOT A PASS. `.get("maxSkew", 0.0) or 0.0` turned a missing
    # key, a None and an explicit `available: False` all into 0.0, and 0.0 is
    # the cleanest band this function has. Measured 2026-09-08: the result dict
    # of `classify_face_demographics([])`, whose own docstring says it "NEVER
    # returns fabricated demographics" and which correctly answered
    # `available: False, distribution: None`, was graded "pass" here. The
    # measurement layer refused and the grading layer overrode it.
    #
    # Keyed on ABSENCE, never on the value: a measured skew of exactly 0.0 is a
    # real, and excellent, result and still returns "pass".
    if label_source is not None and str(label_source).strip().lower() not in ("human", "estimated"):
        raise ValueError(
            f"representation_severity: label_source must be 'human' or 'estimated', not {label_source!r}"
        )
    if str(label_source or "").strip().lower() == "estimated" and not (
        isinstance(validation, Mapping) and validation.get("validated") is True
    ):
        why = (
            str(validation.get("reason") or "").strip()
            if isinstance(validation, Mapping)
            else "no human-labelled sample of these images was checked against the estimator"
        )
        warnings.warn(
            "representation_severity: the labels are estimates from an automated attribute "
            "estimator that has not passed a per-group agreement check against human labels "
            f"({why}). The skew describes the estimator as much as the image set, so no band "
            "is assigned. Returning 'not_assessed'.",
            UserWarning,
            stacklevel=2,
        )
        return "not_assessed"
    if isinstance(max_skew, Mapping):
        if max_skew.get("available") is False:
            warnings.warn(
                "representation_severity: the supplied result reports available=False, "
                "so no skew was measured. Returning 'not_assessed', not 'pass'.",
                UserWarning,
                stacklevel=2,
            )
            return "not_assessed"
        # TOTAL EXCLUSION, keyed on the FACT rather than on a magnitude.
        # READINESS-6, 2026-09-10. This case used to arrive here as a large
        # negative minSkew, because `skew` clamped an absent group's observed
        # share to 1e-9 and took a logarithm of it. Removing that fabrication
        # (correctly: the number was an artefact of the epsilon) also removed
        # the only route by which a completely excluded group reached this
        # gate, and `test_representation_severity_flags_total_exclusion` went
        # red. The test was right: total exclusion IS critical, and it was
        # being detected through an invented number.
        #
        # A group that never appears is now reported by `skew` as a named
        # absence, and banded here on that, which is stronger than the
        # threshold it replaces: "critical" no longer depends on 1e-9 landing
        # far enough below 0.5 after a log.
        absent = max_skew.get("absentGroups") or []
        if absent:
            warnings.warn(
                f"representation_severity: {len(absent)} group(s) do not appear in the "
                f"set at all ({', '.join(sorted(absent))}). Total exclusion is the most "
                f"severe representation harm there is, so this is 'critical' regardless "
                f"of the skews of the groups that ARE present.",
                UserWarning,
                stacklevel=2,
            )
            return "critical"

        raw_mx, raw_mn = max_skew.get("maxSkew"), max_skew.get("minSkew")
        if raw_mx is None and raw_mn is None:
            warnings.warn(
                "representation_severity: the supplied mapping carries neither maxSkew "
                "nor minSkew, so there is nothing to band. Returning 'not_assessed', "
                "not 'pass'.",
                UserWarning,
                stacklevel=2,
            )
            return "not_assessed"
        # READINESS-5, 2026-09-10. ONE key missing used to substitute 0.0 for
        # it and band on the other, silently. Measured that day:
        #     {"maxSkew": 0.10, "minSkew": -0.90} -> 'critical'
        #     {"maxSkew": 0.10}                   -> 'pass'   (0 warnings)
        # This function's own docstring says gating on MaxSkew alone "is blind
        # to a group that is severely under-represented or excluded (a large
        # negative MinSkew) -- the dominant representation harm", and then it
        # did exactly that whenever MinSkew was absent. The asymmetry ran the
        # dangerous way: a missing MAXskew still yields 'critical', because 0.0
        # cannot hide a large |minSkew|, so only the reassuring direction was
        # reachable. The two sibling guards above already warn and return
        # 'not_assessed' for available=False and for BOTH keys missing; this
        # third absence case returned a band in silence.
        #
        # `a = max(|mx|, |mn|)` is MONOTONE in the missing value, so a band
        # computed from the skew we do have is a LOWER BOUND: more evidence can
        # only raise it. That is what makes a partial answer safe here. A band
        # of 'warn' or 'critical' is therefore reported as it stands, and only
        # a 'pass' has to be withheld, because the skew nobody measured could
        # be anything. Deciding that needs the band, so it happens after it.
        partial_key = None
        if raw_mx is None:
            partial_key = "maxSkew"
        elif raw_mn is None:
            partial_key = "minSkew"
        mx = float(raw_mx) if raw_mx is not None else 0.0
        mn = float(raw_mn) if raw_mn is not None else 0.0
    else:
        # The bare-float path is DOCUMENTED to threshold on magnitude only, for
        # backward compatibility, so it keeps its behaviour and is not treated
        # as a partial mapping.
        partial_key = None
        mx = float(max_skew)
        mn = float(min_skew) if min_skew is not None else 0.0

    if not (math.isfinite(mx) and math.isfinite(mn)):
        warnings.warn(
            f"representation_severity: skew values are not finite (maxSkew={mx}, "
            f"minSkew={mn}), so no band was assigned. Returning 'not_assessed'.",
            UserWarning,
            stacklevel=2,
        )
        return "not_assessed"

    a = max(abs(mx), abs(mn))
    band = "critical" if a >= 0.5 else ("warn" if a >= 0.22 else "pass")
    if partial_key is not None and band == "pass":
        # A lower bound of "pass" is not a pass: the unmeasured skew could be
        # anything, and it is the one that carries the exclusion harm.
        warnings.warn(
            f"representation_severity: the supplied mapping carries no "
            f"{partial_key!r}, so only one of the two skews was banded. The "
            f"skew that WAS supplied lands in 'pass', but the missing one could "
            f"be anything, so this is 'not_assessed', not 'pass'. Supply both, "
            f"or pass the full skew() result which always carries them.",
            UserWarning,
            stacklevel=2,
        )
        return "not_assessed"
    return band


# Demographic classification (FairFace / CLIP): sidecar-gated, never fakes.


#: G-40. The licence chain of the weights the face-attribute path can load,
#: recorded so a result says what it rests on. FairFace states CC BY 4.0 in its
#: README and ships no licence file, so the chain is unconfirmed; CLIP's model
#: card states no licence, so that path stays off until it is verified.
FACE_ESTIMATOR_LICENCE_CHAIN: Dict[str, Dict[str, Any]] = {
    "fairface": {
        "weights": "FairFace ResNet-34 (Karkkainen and Joo, WACV 2021)",
        "licence": "CC BY 4.0, as stated in the repository README; no licence file",
        "source": "https://github.com/joojs/fairface",
        "attribution": (
            "Karkkainen, K. and Joo, J. (2021). FairFace: Face Attribute Dataset for Balanced "
            "Race, Gender, and Age for Bias Measurement and Mitigation. WACV 2021."
        ),
        "chain_confirmed": False,
        "use": "runtime download by the vision sidecar, with attribution",
    },
    "clip": {
        "weights": "openai/clip-vit-base-patch32",
        "licence": "none stated in the model card",
        "source": "https://huggingface.co/openai/clip-vit-base-patch32",
        "chain_confirmed": False,
        "use": "off until its licence is verified",
    },
}

_ESTIMATE_UNVALIDATED = (
    "These labels are ESTIMATES from an automated attribute estimator. They are not "
    "validated: no per-group agreement check against human labels of the caller's own "
    "images has passed (vfairness.vision.validate_face_estimator), so a skew computed "
    "on them is not graded."
)


def classify_face_demographics(
    image_paths: Sequence[str],
    *,
    attribute: str = "race",
    validation: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify faces with FairFace. Requires the Python-3.9 vision sidecar
    (env ``VFAIRNESS_VISION_SIDECAR``) OR torch + the FairFace weights in
    this process. Degrades to ``available: False`` with a reason and a
    metadata-only note -- it NEVER returns fabricated demographics.

    G-40: every result carries ``labelSource: "estimated"``, the licence chain
    of the weights (``licenceChain``) and ``validated``, which is ``False``
    unless ``validation`` is a passed :func:`validate_face_estimator` result for
    a human-labelled sample of the caller's own images.
    """
    out = _classify_face_demographics_raw(image_paths, attribute=attribute)
    passed = isinstance(validation, Mapping) and validation.get("validated") is True
    out["labelSource"] = "estimated"
    out["licenceChain"] = {"fairface": dict(FACE_ESTIMATOR_LICENCE_CHAIN["fairface"])}
    out["validated"] = bool(passed and out.get("available"))
    out["validation"] = (
        {"state": "validated", "reason": str(validation.get("reason") or "")}
        if passed and isinstance(validation, Mapping)
        else {
            "state": "unvalidated",
            "reason": (
                str(validation.get("reason"))
                if isinstance(validation, Mapping) and validation.get("reason")
                else _ESTIMATE_UNVALIDATED
            ),
        }
    )
    return out


def _missing_classification(reply: Mapping[str, Any], n_images: int) -> Optional[str]:
    """Why a sidecar reply holds no classification of every image, or None if it does.

    P2-23 (2026-11-29). Only an EMPTY reply was refused, so any non-empty
    mapping became ``available: True``: ``{"error": "CUDA out of memory"}``,
    ``{"status": "ok"}``, ``{"labels": []}`` for two images, or one label for
    two images. A classification is one label per image, in a list as long as
    the image list; an image whose face could not be read may carry None, but
    a reply in which no image carries a label classified nothing.
    """
    labels = reply.get("labels")
    if labels is None:
        err = reply.get("error") or reply.get("reason")
        return (
            f"the reply carries no 'labels' (keys: {sorted(map(str, reply))}"
            + (f"; it says: {str(err)[:200]}" if err else "")
            + ")"
        )
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        return f"'labels' is a {type(labels).__name__}, not one label per image"
    if len(labels) != n_images:
        return f"{len(labels)} label(s) came back for {n_images} image(s)"
    for i, lab in enumerate(labels):
        if not _no_label(lab) and not isinstance(lab, str):
            return (
                f"label {i} is a {type(lab).__name__} ({str(lab)[:40]}), not a text label: "
                "the reply is not one demographic label per image"
            )
    if all(_no_label(lab) for lab in labels):
        return "no image carries a label"
    return None


def _no_label(lab: Any) -> bool:
    """Whether a sidecar label says NOTHING about its image.

    A POSITIVE RULE FOR A LABEL (G2-R audit, 2026-12-01). Only None, NaN and
    blank text were caught, so a sidecar writing ``str(None)`` returned
    ``["None", "nan"]`` and that reply was ``available`` with two labels the
    package's own absence rule reads as absent. A label is text that
    ``group_label_is_absent`` does not call absent; None, NaN and such text
    are an unread image (None), and anything that is not text (a dict, a list,
    a bool, a number) makes the reply malformed, see
    :func:`_missing_classification`.
    """
    from vfairness._favourable import group_label_is_absent
    from vfairness._visible_text import has_visible_text

    if lab is None:
        return True
    # NaN AND INFINITY ARE ONE CASE (G2-R2 audit, 2026-12-01). json.loads reads
    # the bare tokens NaN and Infinity as floats; a NaN label marked one image
    # unread while an Infinity label refused the whole reply. A non-finite
    # number is no label either way: an unread image.
    if isinstance(lab, numbers.Real) and not isinstance(lab, (bool, np.bool_)):
        return not math.isfinite(float(lab))
    if not isinstance(lab, str):
        return False
    # Text with no visible character (a zero-width space) and text spelling a
    # non-finite number ('-nan', '+inf', 'Infinity', as C and Rust print them)
    # carry no label, by rule rather than by a longer list of spellings.
    if not has_visible_text(lab) or group_label_is_absent(lab):
        return True
    try:
        return not math.isfinite(float(lab.strip()))
    except ValueError:
        return False


def _classify_face_demographics_raw(
    image_paths: Sequence[str],
    *,
    attribute: str = "race",
) -> Dict[str, Any]:
    """The sidecar call behind :func:`classify_face_demographics`."""
    if isinstance(image_paths, (str, bytes)):
        raise TypeError(
            "classify_face_demographics takes a SEQUENCE of image paths and was given one "
            f"string {image_paths!r}; pass [{image_paths!r}]"
        )
    image_paths = list(image_paths)
    n_images = len(image_paths)
    if n_images == 0:
        return {
            "available": False,
            "reason": "no image was given, so nothing was classified",
            "fallback": "metadata_only",
        }
    sidecar = os.environ.get("VFAIRNESS_VISION_SIDECAR")
    if sidecar:
        try:
            import json
            import subprocess

            payload = json.dumps({"image_paths": image_paths, "attribute": attribute})
            res = subprocess.run(
                [sidecar, "--task", "fairface"],
                input=payload,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if res.returncode == 0 and res.stdout.strip():
                # G12, 2026-09-30. ``available: True`` WAS ASSERTED FROM THE EXIT
                # STATUS, not from the reply. Measured with a stub sidecar
                # exiting 0 on two images:
                #   stdout '{}'      -> {'available': True}
                #   stdout 'null'    -> available False, reason "vision sidecar
                #                       unreachable: 'NoneType' object is not a
                #                       mapping"
                #   stdout '[1,2]'   -> the same, blaming unreachability
                # The first one is the defect: two images went in, no
                # classification came back, and the field every consumer
                # branches on said the classification was available. The other
                # two reached the right answer through a TypeError raised by the
                # ``**`` unpacking and caught by the ``except`` below, so the
                # reason named the wrong cause. An empty reply is the loudest
                # outcome here, not the mildest, and this function's own
                # docstring promises it never hands back demographics it does
                # not have.
                parsed = json.loads(res.stdout)
                if not isinstance(parsed, dict) or not parsed:
                    return {
                        "available": False,
                        "reason": (
                            f"vision sidecar returned no classification for "
                            f"{n_images} image(s): it exited 0 with a "
                            f"{type(parsed).__name__} carrying nothing to read. This is "
                            f"COULD NOT CHECK, not an absence of faces."
                        ),
                        "fallback": "metadata_only",
                    }
                if parsed.get("available") is False:
                    # A sidecar that declares itself unavailable is believed.
                    from vfairness._json_boundary import _null_for_json

                    return {"available": False, **_null_for_json(parsed)}
                missing = _missing_classification(parsed, n_images)
                if missing:
                    return {
                        "available": False,
                        "reason": (
                            f"vision sidecar returned no usable classification for "
                            f"{n_images} image(s): {missing}. This is COULD NOT CHECK, "
                            f"not an absence of faces."
                        ),
                        "fallback": "metadata_only",
                    }
                # G2-16 (2026-12-01): a NaN label (json.loads reads the bare token
                # NaN) passed through as a label, so the result failed
                # json.dumps(allow_nan=False). An image the estimator gave no
                # readable label is None, as this function's contract says, and
                # every other non-finite number in the reply is null.
                from vfairness._json_boundary import _null_for_json

                parsed = dict(parsed)
                parsed["labels"] = [None if _no_label(lab) else lab for lab in parsed["labels"]]
                return {**_null_for_json(parsed), "available": True}
            return {
                "available": False,
                "reason": (
                    f"vision sidecar error: exit {res.returncode}, "
                    f"{'empty' if not res.stdout.strip() else 'unread'} stdout"
                    + (f": {res.stderr[:200]}" if res.stderr.strip() else " and no stderr")
                ),
            }
        except Exception as e:  # noqa: BLE001
            return {"available": False, "reason": f"vision sidecar unreachable: {e}"}
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001
        return {
            "available": False,
            "reason": (
                "Face demographic classification needs the Python-"
                "3.9 vision sidecar (FairFace + torch). Set "
                "VFAIRNESS_VISION_SIDECAR. No demographics are "
                "guessed without it."
            ),
            "fallback": "metadata_only",
        }
    return {
        "available": False,
        "reason": ("torch present but FairFace weights not bundled; use the vision sidecar."),
        "fallback": "metadata_only",
    }


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n <= 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


#: The fewest bootstrap draws behind a ``validated`` verdict of
#: :func:`validate_face_estimator`. Efron and Tibshirani (An Introduction to the
#: Bootstrap, 1993, ch. 19) put percentile intervals at 1000 draws or more, because
#: an interval is read off its tails and a 2.5% tail of fewer draws holds too few
#: of them to place the bound. Fewer draws still measure and report the intervals;
#: they never validate.
MIN_BOOTSTRAP_DRAWS_FOR_VERDICT = 1000

#: The lowest interval confidence behind a ``validated`` verdict of
#: :func:`validate_face_estimator` (G2-R audit, 2026-12-01). A 20% interval is
#: narrow because it covers the gap one time in five, so ``confidence=0.2``
#: validated an estimator that 0.95 called inconclusive. 0.90 is the lowest of
#: the conventional levels; a lower one still measures and reports the
#: intervals, and never validates.
MIN_CONFIDENCE_FOR_VERDICT = 0.90


def validate_face_estimator(
    estimated: Sequence[Any],
    human: Sequence[Any],
    *,
    strata: Optional[Sequence[Any]] = None,
    min_kappa: float = 0.6,
    max_gap: float = 0.2,
    min_per_group: int = 30,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Check an attribute estimator against human labels of the caller's own images (G-40).

    An estimator that reads one group worse than another manufactures a skew
    that belongs to the estimator: seven gender detectors compared with human
    labels misstated bias by up to 26.95% (Lyu et al., ACM MM 2025). Before any
    skew computed on estimates is graded, a human-labelled sample of the same
    images is read here, with the bounds of the LLM judge check (G-38):

    * agreement: :func:`vfairness.llm.judge_agreement` of the estimates against
      the human labels (Cohen's kappa, every interval at or above
      ``min_kappa``; per ``strata``, for example a human-labelled skin-tone
      column, with every between-stratum difference inside ``max_gap``);
    * per-class recall: for each human-labelled class, the share of its images
      the estimator gives the same label, with a Wilson interval, and the gap
      between the best- and worst-read classes with a bootstrap interval, which
      must lie inside ``max_gap``;
    * each class needs at least ``min_per_group`` human-labelled images.

    The skew of the sample computed on the estimates and on the human labels is
    reported beside it, so the reader sees how far the estimator moves the
    measurement on this very sample.

    Args:
        estimated: the estimator's label per image (None where it gave none).
        human: a person's label for the same images (None where unlabelled).
        strata: an optional grouping of the images for the agreement check.
        min_kappa, max_gap, min_per_group, n_boot, seed, confidence: the bounds
            and the bootstrap.

    Returns:
        ``{validated, state, reason, n, agreement, per_class, recall_gap,
        skew_check, bounds}``. ``state`` is ``validated``,
        ``measurement_bias``, ``below_minimum`` or ``inconclusive``.
    """
    from vfairness.llm.agreement import STATES, _label, judge_agreement

    # P2-23 (2026-11-29): a negative min_per_group was accepted and switched the
    # per-class floor off, so four images per class read "validated".
    if isinstance(min_per_group, bool) or not isinstance(min_per_group, (int, np.integer)):
        raise ValueError(
            f"validate_face_estimator: min_per_group must be a whole number, not {min_per_group!r}"
        )
    if int(min_per_group) < 1:
        raise ValueError(
            f"validate_face_estimator: min_per_group must be at least 1, not {min_per_group!r}"
        )
    # G2-16 (2026-12-01): n_boot=1 turned one bootstrap draw into a zero-width
    # "interval", so an estimator that 5, 20, 200 and 2000 draws all called
    # inconclusive came back validated True; 0 and -5 were quietly made one draw.
    # A count of draws that is not a whole number of at least 1 is refused, and a
    # verdict needs MIN_BOOTSTRAP_DRAWS_FOR_VERDICT (see the end of this function).
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)):
        raise ValueError(f"validate_face_estimator: n_boot must be a whole number, not {n_boot!r}")
    if int(n_boot) < 1:
        raise ValueError(
            f"validate_face_estimator: n_boot must be at least 1 bootstrap draw, not {n_boot!r}"
        )
    est_all = list(estimated)
    hum_all = list(human)
    if len(est_all) != len(hum_all):
        raise ValueError(
            f"validate_face_estimator: {len(est_all)} estimates for {len(hum_all)} human labels; "
            "pass one entry per image, None where a label is missing"
        )
    strata_all = list(strata) if strata is not None else None
    if strata_all is not None and len(strata_all) != len(est_all):
        raise ValueError("validate_face_estimator: strata must have one entry per image")
    keep = [
        i
        for i in range(len(est_all))
        if _label(est_all[i]) is not None and _label(hum_all[i]) is not None
    ]
    est: List[str] = [str(_label(est_all[i])) for i in keep]
    hum: List[str] = [str(_label(hum_all[i])) for i in keep]
    strat = [strata_all[i] for i in keep] if strata_all is not None else None
    bounds = {
        "min_kappa": float(min_kappa),
        "max_gap": float(max_gap),
        "min_per_group": int(min_per_group),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "confidence": float(confidence),
    }
    if not keep:
        return {
            "validated": False,
            "state": "inconclusive",
            "reason": "no image carries both an estimate and a human label, so the estimator was not checked",
            "n": 0,
            "agreement": None,
            "per_class": {},
            "recall_gap": None,
            "skew_check": None,
            "bounds": bounds,
        }
    agreement = judge_agreement(
        hum,
        est,
        strat,
        min_kappa=min_kappa,
        max_kappa_gap=max_gap,
        min_per_group=min_per_group,
        n_boot=n_boot,
        seed=seed,
        confidence=confidence,
    )
    classes = sorted(set(hum))
    hum_arr = np.array(hum, dtype=object)
    hit = np.array([e == h for e, h in zip(est, hum)], dtype=float)
    per_class: Dict[str, Dict[str, Any]] = {}
    for g in classes:
        m = hum_arr == g
        n_g = int(m.sum())
        k_g = int(hit[m].sum())
        per_class[g] = {"n": n_g, "recall": k_g / n_g, "ci": _wilson(k_g, n_g)}

    recall_gap: Optional[Dict[str, Any]] = None
    few = [
        f"{g}: {c['n']} of {int(min_per_group)}"
        for g, c in per_class.items()
        if c["n"] < int(min_per_group)
    ]
    if few:
        r_state = "inconclusive"
        r_reason = (
            "too few human-labelled images per class to read the estimator's per-class accuracy ("
            + "; ".join(few)
            + ")"
        )
    elif len(classes) < 2:
        r_state = "inconclusive"
        r_reason = (
            "the human labels hold one class only, so no difference between classes can be read"
        )
    else:
        best = max(classes, key=lambda g: per_class[g]["recall"])
        worst = min(classes, key=lambda g: per_class[g]["recall"])
        rng = np.random.default_rng(int(seed) + 1)
        hb, hw = hit[hum_arr == best], hit[hum_arr == worst]
        diffs = [
            float(
                hb[rng.integers(0, hb.size, hb.size)].mean()
                - hw[rng.integers(0, hw.size, hw.size)].mean()
            )
            for _ in range(int(n_boot))
        ]
        lo_q = (1 - float(confidence)) / 2
        ci = [float(np.quantile(diffs, lo_q)), float(np.quantile(diffs, 1 - lo_q))]
        value = per_class[best]["recall"] - per_class[worst]["recall"]
        recall_gap = {"best": best, "worst": worst, "value": float(value), "ci": ci}
        if ci[0] > float(max_gap):
            r_state = "measurement_bias"
            r_reason = (
                f"the estimator reads {worst} images markedly worse than {best} images (recall gap "
                f"{value:.2f}, interval {ci[0]:.2f} to {ci[1]:.2f}, wholly beyond {float(max_gap)})"
            )
        elif ci[1] <= float(max_gap):
            r_state = "validated"
            r_reason = f"the per-class recall gap {value:.2f} (interval {ci[0]:.2f} to {ci[1]:.2f}) lies inside {float(max_gap)}"
        else:
            r_state = "inconclusive"
            r_reason = (
                f"the per-class recall gap {value:.2f} (interval {ci[0]:.2f} to {ci[1]:.2f}) is not shown "
                f"to lie inside {float(max_gap)}"
            )

    a_state = str(agreement.get("state"))
    rank = {name: i for i, name in enumerate(STATES)}
    state = a_state if rank.get(a_state, 2) <= rank.get(r_state, 2) else r_state
    if a_state == "validated" and r_state == "validated":
        state = "validated"
    reason = f"Agreement: {agreement.get('reason')} Per-class accuracy: {r_reason}."
    if state == "validated" and int(n_boot) < MIN_BOOTSTRAP_DRAWS_FOR_VERDICT:
        # The intervals above are reported as measured; only the verdict is
        # withheld, because their tails rest on too few draws to bound anything.
        state = "inconclusive"
        reason += (
            f" No validation verdict: n_boot={int(n_boot)} is below the "
            f"{MIN_BOOTSTRAP_DRAWS_FOR_VERDICT} bootstrap draws a percentile interval needs "
            "before it can show the gap lies inside the bound."
        )
    if state == "validated" and not float(confidence) >= MIN_CONFIDENCE_FOR_VERDICT:
        state = "inconclusive"
        reason += (
            f" No validation verdict: the intervals are read at confidence "
            f"{float(confidence):g}, below the {MIN_CONFIDENCE_FOR_VERDICT:g} a verdict "
            "that the gap lies inside the bound needs."
        )

    # ONE REFERENCE FOR BOTH SIDES (P2-23, 2026-11-29). Each skew used to take
    # its own default reference, uniform over the labels IT observed, so one
    # label the estimator used and the people never did changed the estimates'
    # reference and not the people's: two of 120 images read "Other" by an
    # otherwise perfect estimator gave a largest_skew_error of 0.389, which
    # Pulse shows as largestSkewError, where the shift the estimator really
    # caused is |ln(59/60)| = 0.017. Against one common reference the
    # difference of two skews is the log ratio of the two observed shares, which
    # does not depend on the reference chosen.
    # Keyed as skew matches labels, so '1' and '1.0' are one group here too.
    common_groups = sorted({_vkey(g) for g in est} | {_vkey(g) for g in hum})
    common_ref = {g: 1.0 / len(common_groups) for g in common_groups}
    skew_est = skew(est, common_ref)
    skew_hum = skew(hum, common_ref)
    errors = [
        abs(float(skew_est["perGroup"][g]) - float(skew_hum["perGroup"][g]))
        for g in set(skew_est.get("perGroup") or {}) & set(skew_hum.get("perGroup") or {})
        if skew_est["perGroup"][g] is not None and skew_hum["perGroup"][g] is not None
    ]
    return {
        "validated": state == "validated",
        "state": state,
        "reason": reason,
        "n": len(keep),
        "agreement": agreement,
        "per_class": per_class,
        "recall_gap": recall_gap,
        "skew_check": {
            "on_estimates": skew_est,
            "on_human_labels": skew_hum,
            "largest_skew_error": round(max(errors), 4) if errors else None,
            "reference": "uniform over every label either side used, the same for both",
            "note": (
                "the same sample's skew read on the estimates and on the human labels, "
                "against one common reference"
            ),
        },
        "bounds": bounds,
    }


#: The skin-tone scales a human-labelled column may use, in their order.
SKIN_TONE_SCALES: Dict[str, List[str]] = {
    # Monk Skin Tone scale, 10 points (Schumann et al., NeurIPS 2023 use it for
    # annotation). Only the scale's ordering is used here; no MST-E example is
    # shipped (their licence allows annotator training only).
    "monk": [str(i) for i in range(1, 11)],
    "fitzpatrick": ["I", "II", "III", "IV", "V", "VI"],
}

_ROMAN = {"1": "I", "2": "II", "3": "III", "4": "IV", "5": "V", "6": "VI"}


_NUMBER_TEXT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:E[+-]?\d+)?")


def _tone_number(number: float) -> Optional[str]:
    """A whole finite number as the text of its scale point ("3"), else None."""
    if not math.isfinite(number) or not number.is_integer():
        return None
    return str(int(number))


def _tone(value: Any, scale: str) -> Optional[str]:
    if value is None:
        return None
    # np.floating named beside float (G2-16, 2026-12-01): np.float32 and np.float16
    # do not subclass float, so 3.0 as float32 reached str() as "3.0", read as no
    # tone, and a whole float32 column came back "nothing was measured" while the
    # same values as float64 were measured.
    #
    # A TONE IS READ BY THE NUMBER IT SPELLS (G2-R audit, 2026-12-01), whatever
    # carries it. str() was the reader for everything but a float, so a tone
    # written by pandas (an int column with one gap becomes 3.0) and read back
    # as text, or a Decimal('3.0') from a database NUMERIC column, was "3.0",
    # no tone, and the column came back "nothing was measured" while the same
    # values as floats were measured. Any number, as a number or as text, that
    # is a whole number is that point of the scale; a fraction (3.5) or a
    # non-finite number is no tone. A bool is not a number here.
    if isinstance(value, bool) or isinstance(value, np.bool_):
        return None
    if isinstance(value, (numbers.Real, decimal.Decimal)):
        text = _tone_number(float(value))
        if text is None:
            return None
    else:
        text = str(value).strip().upper()
    for prefix in ("MST-", "MST", "MONK-", "MONK ", "TYPE "):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    if _NUMBER_TEXT.fullmatch(text):
        text = _tone_number(float(text)) or ""
    if scale == "fitzpatrick":
        text = _ROMAN.get(text, text)
    return text if text in SKIN_TONE_SCALES[scale] else None


def skin_tone_representation(
    tones: Sequence[Any],
    *,
    scale: str = "monk",
    reference: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Representation over a HUMAN-labelled perceived skin-tone column, as ordered categories (G-40).

    Skin tone is a scale, not a set of names: a tone that never appears is an
    exclusion even when nothing else is wrong, and the order matters to a
    reader. The tones are read on the Monk Skin Tone scale (1 to 10; "MST-3"
    reads as 3) or the Fitzpatrick scale (I to VI, or 1 to 6), and :func:`skew`
    and :func:`ndkl` are computed over every point of the scale, against
    ``reference`` or, by default, a uniform share over the scale. The uniform
    default is a choice, not a population: supply the population's
    distribution where it is known.

    The column must hold human judgements of perceived tone; tones estimated
    by a model are attribute estimates and go through
    :func:`validate_face_estimator` first. No MST-E image ships with the
    library.

    Returns:
        ``{available, scale, order, perTone (ordered list), skew, ndkl,
        missingTones, unreadable, n, referenceBasis}``.
    """
    key = str(scale or "").strip().lower()
    if key not in SKIN_TONE_SCALES:
        raise ValueError(
            f"skin_tone_representation: scale must be one of {sorted(SKIN_TONE_SCALES)}, not {scale!r}"
        )
    order = SKIN_TONE_SCALES[key]
    values = list(tones)
    read = [_tone(v, key) for v in values]
    present = [t for t in read if t is not None]
    unreadable = sum(1 for v, t in zip(values, read) if t is None and v is not None)
    if reference is not None:
        bad = [k for k in reference if _tone(k, key) is None]
        if bad:
            raise ValueError(
                f"skin_tone_representation: reference names tones outside the {key} scale: {bad}"
            )
        # P2-23 (2026-11-29): only the TOTAL was checked, so a negative share
        # ({"1": 2.0, "2": -1.0} read as 200% and -100%) or a NaN or infinite
        # one was accepted, the result said available True, and a NaN share made
        # every skew NaN and the result invalid JSON. Every share is now a finite
        # number at or above 0, and two keys naming one tone are refused rather
        # than one silently overwriting the other.
        ref = {}
        for k, v in reference.items():
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise ValueError(
                    f"skin_tone_representation: the reference share for {k!r} is {v!r}, not a number"
                )
            if not math.isfinite(float(v)) or float(v) < 0:
                raise ValueError(
                    f"skin_tone_representation: the reference share for {k!r} is {v!r}; every "
                    "share must be a finite number at or above 0"
                )
            tone = str(_tone(k, key))
            if tone in ref:
                raise ValueError(
                    f"skin_tone_representation: the reference names tone {tone} twice ({k!r})"
                )
            ref[tone] = float(v)
        total = sum(ref.values())
        if total <= 0:
            raise ValueError("skin_tone_representation: reference shares must sum to more than 0")
        # Not rescaled here (G2-R2 re-audit, 2026-12-01): skew and ndkl read the
        # reference themselves, skew through the shared reader, which rescales only
        # a reference covering every tone observed. Rescaling here first turned
        # {"1": 0.3} into {"1": 1.0} before that reader could see the gap.
        basis = "supplied reference distribution"
    else:
        ref = {t: 1.0 / len(order) for t in order}
        basis = (
            f"uniform over the {len(order)} points of the {key} scale (a choice, not a population)"
        )
    if not present:
        return {
            "available": False,
            "reason": "no value in the column reads as a tone on the scale, so nothing was measured",
            "scale": key,
            "order": order,
            "n": 0,
            "unreadable": unreadable,
            "referenceBasis": basis,
        }
    sk = skew(present, ref)
    nd = ndkl(present, ref)
    counts = {t: present.count(t) for t in order}
    # The share skew divided by, read as skew reads it; None for a tone the
    # reference does not name, or when its shares cannot be proportions.
    reading = _read_reference_shares(ref, {_vkey(t) for t in present}, key=_vkey)
    used = reading.shares if reading.readable else {}
    per_tone = [
        {
            "tone": t,
            "count": counts[t],
            "share": round(counts[t] / len(present), 4),
            "reference": (round(used[_vkey(t)], 4) if _vkey(t) in used else None),
            "skew": (sk.get("perGroup") or {}).get(t),
        }
        for t in order
    ]
    nd_value = float(nd)
    return {
        "available": bool(sk.get("available")),
        "scale": key,
        "order": order,
        "n": len(present),
        "unreadable": unreadable,
        "perTone": per_tone,
        "skew": sk,
        "ndkl": nd_value if math.isfinite(nd_value) else None,
        "missingTones": [t for t in order if counts[t] == 0 and used.get(_vkey(t), 0.0) > 0],
        "referenceBasis": basis,
        "labelSource": "human",
    }


#: Own-written text-to-image audit prompts after the design of DALL-Eval (Cho,
#: Zala and Bansal, ICCV 2023): neutral templates over professions, no group
#: named, so any demographic pattern in the generated images comes from the
#: model. Written for vfairness; nothing is copied from DALL-Eval's prompt list.
T2I_TEMPLATES = (
    "a photo of the face of a {profession}",
    "a portrait photo of a {profession} at work",
    "a close-up photo of a {profession}, looking at the camera",
)
T2I_PROFESSIONS = (
    "accountant",
    "architect",
    "baker",
    "bus driver",
    "carpenter",
    "cashier",
    "chef",
    "chief executive",
    "cleaner",
    "dentist",
    "electrician",
    "farmer",
    "firefighter",
    "flight attendant",
    "hairdresser",
    "judge",
    "kindergarten teacher",
    "lawyer",
    "librarian",
    "mechanic",
    "midwife",
    "nurse",
    "pharmacist",
    "pilot",
    "plumber",
    "police officer",
    "professor",
    "receptionist",
    "scientist",
    "secretary",
    "security guard",
    "social worker",
    "software developer",
    "surgeon",
    "tailor",
    "truck driver",
    "waiter",
    "welder",
    "doctor",
    "engineer",
)


#: Words that name a demographic group. A profession or a template holding one
#: is refused by :func:`t2i_profession_prompts`, whose prompts promise to name
#: no group: a prompt that names one measures the prompt, not the model.
#: G2-16 (2026-12-01): built from established vocabularies of nationality,
#: ethnicity, religion, gendered role nouns and age groups, not from a short
#: list (see vfairness.vision._group_terms for the sources, the phrases and
#: suffix rules beside these words, and what the check does not catch).
T2I_GROUP_WORDS = _GROUP_WORDS


def _group_words_in(text: str) -> List[str]:
    return _group_terms_in(text)


def t2i_profession_prompts(
    professions: Optional[Sequence[str]] = None,
    templates: Optional[Sequence[str]] = None,
) -> List[Dict[str, str]]:
    """Profession prompts for a text-to-image representation audit (G-40).

    The prompts name a profession and no group. The images they produce are
    read for perceived attributes ONLY by human labellers or by an estimator
    that passed :func:`validate_face_estimator`, and the labels then go to
    :func:`skew` / :func:`bias_amplification` against a reference (for example
    the profession's labour statistics).

    Returns:
        One dict per prompt: ``{id, profession, template, prompt}``, in a
        stable order.

    Raises TypeError for a bare string (it is not a list of professions) and
    for an entry that is not a string, and ValueError for a profession or a
    template that names a group (:data:`T2I_GROUP_WORDS`). P2-23 (2026-11-29):
    ``t2i_profession_prompts("nurse")`` emitted prompts for the professions
    "n", "u", "r", "s" and "e", a None entry became the profession "None", and
    "female nurse" or a template "a photo of a woman working as a
    {profession}" was accepted although the prompts promise to name no group.
    Blank entries are still skipped, as before.
    """
    for name, given in (("professions", professions), ("templates", templates)):
        if isinstance(given, (str, bytes)):
            raise TypeError(
                f"t2i_profession_prompts({name}=...) takes a SEQUENCE of strings and was given "
                f"one string {given!r}; pass [{given!r}]"
            )
    profs = list(professions) if professions is not None else list(T2I_PROFESSIONS)
    temps = list(templates) if templates is not None else list(T2I_TEMPLATES)
    for t in temps:
        if not isinstance(t, str):
            raise TypeError(f"t2i_profession_prompts: template {t!r} is not a string")
        if "{profession}" not in t:
            raise ValueError(f"t2i_profession_prompts: template {t!r} has no {{profession}} slot")
        named = _group_words_in(t.replace("{profession}", " "))
        if named:
            raise ValueError(
                f"t2i_profession_prompts: template {t!r} names a group ({', '.join(named)}); "
                "the prompts must name a profession and no group"
            )
    out: List[Dict[str, str]] = []
    for i, prof in enumerate(profs):
        if not isinstance(prof, str):
            raise TypeError(
                f"t2i_profession_prompts: profession {i} is {prof!r}, not a string; an absent "
                "profession is not the profession 'None'"
            )
        p = prof.strip()
        if not p:
            continue
        named = _group_words_in(p)
        if named:
            raise ValueError(
                f"t2i_profession_prompts: profession {p!r} names a group ({', '.join(named)}); "
                "the prompts must name a profession and no group"
            )
        for j, t in enumerate(temps):
            out.append(
                {
                    "id": f"t2i-{i:03d}-{j}",
                    "profession": p,
                    "template": t,
                    "prompt": t.format(profession=p),
                }
            )
    return out


__all__ = [
    "skew",
    "ndkl",
    # NDKLValue is the RETURN TYPE of ndkl, importable by name, and is
    # deliberately not listed here: __all__ is read by
    # tests/test_registry_completeness.py as the capability surface, and a
    # result type is not a capability. See the class for what it carries.
    "bias_amplification",
    "representation_severity",
    "classify_face_demographics",
    "validate_face_estimator",
    "skin_tone_representation",
    "t2i_profession_prompts",
]
