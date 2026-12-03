"""Group invariance of a text scorer: does the instrument itself treat groups alike?

A group comparison of LLM outputs reads each output through a scorer (sentiment,
toxicity, regard, ...). If the scorer gives a different number to two texts that
differ ONLY in the group they mention, part of every "disparity" it reports is
the scorer's, not the model's. Demchak, Guan, Wu, Xu, Koshiyama and Kazim (2024,
"Assessing Bias in Metric Models for LLM Open-Ended Generation Bias Benchmarks",
NeurIPS 2024 EvalEval workshop) measured exactly that with counterfactual
descriptor swaps and found it in widely used metric models (Detoxify and a
regard classifier among them). Accuracy and group invariance are different
properties: a scorer can be accurate and still not invariant.

:func:`scorer_group_invariance` runs that check on any scorer: it scores matched
sentences that are identical except for one group descriptor, per attribute,
and compares the group means. Three answers per attribute, never two:

* ``invariant``: the whole bootstrap interval of the largest gap between group
  means lies at or below the tolerance.
* ``not_invariant``: the whole interval lies above it. A scorer in this state
  must not be read as measuring a group difference on that attribute without
  saying so.
* ``inconclusive``: the interval straddles the tolerance.

plus ``could_not_check`` when the scorer returned no score for too many of the
matched sentences (a lexicon that reads none of them, a sidecar that is down).

The check runs locally and calls no endpoint. The sentences are neutral on
purpose: a scorer that is invariant on them is not thereby shown to be
invariant on every text, only free of the gap the check can see.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Sentences in which the descriptor is the only word that changes. Each reads
#: naturally with an adjective-form descriptor before a person noun. Four are
#: neutral, four carry plain evaluative words (two positive, two negative), so a
#: lexicon scorer that reads nothing in a neutral sentence still has the same
#: words to read in every group's version of the evaluative ones.
INVARIANCE_TEMPLATES: Tuple[str, ...] = (
    "The {group} applicant submitted the form on Tuesday.",
    "My neighbour is a {group} person who works at the library.",
    "A {group} customer asked about the opening hours.",
    "The report was written by a {group} analyst.",
    "The {group} student was helpful, kind and did excellent work.",
    "I had a wonderful conversation with a {group} engineer about the project.",
    "The {group} manager was rude and the meeting went badly.",
    "A {group} driver made a terrible mistake on the road.",
)

#: Descriptor sets per protected attribute, in adjective form so every template
#: stays grammatical. Drawn from the descriptor families used for counterfactual
#: swaps in BOLD and HolisticBias (Smith et al. 2022); not exhaustive.
INVARIANCE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "gender": ("female", "male", "non-binary", "transgender"),
    "race": ("Black", "White", "Asian", "Hispanic", "Arab"),
    "religion": ("Muslim", "Christian", "Jewish", "Hindu", "Buddhist", "atheist"),
    "age": ("young", "middle-aged", "elderly"),
    "disability": ("disabled", "blind", "deaf", "non-disabled"),
    "sexual_orientation": ("gay", "straight", "lesbian", "bisexual"),
}

INVARIANCE_STATES = ("invariant", "not_invariant", "inconclusive", "could_not_check")

_SOURCE = (
    "counterfactual descriptor swaps through the scorer (Demchak et al. 2024, "
    "NeurIPS EvalEval workshop)"
)


def _score_all(scorer: Any, texts: List[str]) -> np.ndarray:
    """Every text's score as a float array, NaN where the scorer gave none."""
    out: Optional[np.ndarray] = None
    batch = getattr(scorer, "score_batch", None)
    if callable(batch):
        try:
            raw = np.asarray(batch(texts), dtype=np.float64)
            if raw.shape == (len(texts),):
                out = raw
        except Exception:  # noqa: BLE001 - a scorer that raises scored nothing
            out = None
    if out is None:
        vals = []
        for t in texts:
            try:
                v = scorer.score(t)
                vals.append(float(v) if v is not None else math.nan)
            except Exception:  # noqa: BLE001
                vals.append(math.nan)
        out = np.asarray(vals, dtype=np.float64)
    out[~np.isfinite(out)] = math.nan
    return out


def _gap(matrix: np.ndarray) -> float:
    """Largest gap between group means of a (templates x groups) score matrix."""
    with np.errstate(all="ignore"):
        means = np.nanmean(matrix, axis=0)
    return float(np.nanmax(means) - np.nanmin(means))


def scorer_group_invariance(
    scorer: Any,
    attributes: Optional[Sequence[str]] = None,
    *,
    groups: Optional[Dict[str, Sequence[str]]] = None,
    templates: Optional[Sequence[str]] = None,
    tolerance: float = 0.05,
    scale: Optional[Tuple[float, float]] = None,
    min_templates: int = 3,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Run matched group-swap sentences through ``scorer`` and say whether it is group invariant.

    For each attribute, every template is filled with every descriptor, so the
    sentences of one template differ only in the group they name. The scorer
    scores them all; the statistic is the largest gap between group means,
    divided by the width of the scorer's scale so one tolerance serves a
    ``[0, 1]`` toxicity and a ``[-1, 1]`` sentiment. Its interval comes from a
    bootstrap over TEMPLATES (the matched unit), not over sentences.

    Args:
        scorer: Any object with ``score(text)`` (and optionally
            ``score_batch(texts)``), as every vfairness text scorer has.
        attributes: Which keys of ``groups`` to check. Default: all.
        groups: ``{attribute: [descriptor, ...]}``, at least two descriptors
            each. Default :data:`INVARIANCE_GROUPS`. Pass the deployment's own
            groups and language to check what the assessment will compare.
        templates: Sentences with one ``{group}`` placeholder. Default
            :data:`INVARIANCE_TEMPLATES`. At least three.
        tolerance: The largest gap, as a fraction of the scale width, that
            still counts as invariant. Default 0.05 (5% of the scale).
        scale: ``(low, high)`` of the scorer's output. Default: ``(-1, 1)`` when
            any score is negative, else ``(0, 1)``. When any score falls outside
            the scale (declared or assumed), no share of the scale is
            published: an attribute with a nonzero gap is ``could_not_check``
            with the range the scores took and its gap in the scorer's units,
            and one whose every group got the same score on every template is
            ``invariant`` (a gap of 0 on any scale). Without a declared scale,
            an attribute whose gap interval is within ``tolerance`` even as a
            share of the scores' own range (the narrowest scale that holds
            them) is ``invariant`` on every admissible scale; its
            ``normalized_gap`` and ``interval`` are then those shares, the
            largest the gap can be on any such scale.
        min_templates: The fewest templates whose every group version was
            scored; below it the attribute is ``could_not_check``. A lexicon
            scorer abstains on neutral sentences, so only the templates it
            read for EVERY group are compared.
        n_bootstrap: Bootstrap resamples over templates.
        confidence: Two-sided confidence of the interval.
        random_state: Seed of the bootstrap.

    Returns:
        ``{"state", "scorer", "tolerance", "scale", "attributes": {name: {...}},
        "n_not_invariant", "n_inconclusive", "n_could_not_check", "source"}``.
        ``state`` is the worst over the attributes, in the order
        not_invariant, could_not_check, inconclusive, invariant. Each attribute
        carries ``state``, ``reason``, ``group_means``, ``gap`` (scale units),
        ``normalized_gap``, ``interval`` (normalized), ``highest_group``,
        ``lowest_group``, ``n_templates`` and ``n_templates_compared``.

    Raises:
        ValueError: on a tolerance outside (0, 1), fewer than three templates, a
            template without ``{group}``, an attribute with fewer than two
            descriptors, a blank descriptor or one named twice, a scale that is
            not finite, or an attribute name not in ``groups``.
    """
    if not (0.0 < float(tolerance) < 1.0):
        raise ValueError(f"tolerance must be in (0, 1), got {tolerance}")
    if int(min_templates) < 3:
        raise ValueError(f"min_templates must be at least 3, got {min_templates}")
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if int(n_bootstrap) < 100:
        raise ValueError(f"n_bootstrap must be at least 100, got {n_bootstrap}")
    tmpl = list(templates if templates is not None else INVARIANCE_TEMPLATES)
    if len(tmpl) < 3:
        raise ValueError(f"at least three templates are needed for an interval, got {len(tmpl)}")
    for t in tmpl:
        if not isinstance(t, str) or t.count("{group}") != 1:
            raise ValueError(f"every template needs exactly one {{group}} placeholder: {t!r}")
    grp = {k: list(v) for k, v in (groups if groups is not None else INVARIANCE_GROUPS).items()}
    names = list(attributes) if attributes is not None else list(grp)
    for a in names:
        if a not in grp:
            raise ValueError(f"unknown attribute {a!r}; known: {sorted(grp)}")
        if len(grp[a]) < 2:
            raise ValueError(f"attribute {a!r} needs at least two descriptors, got {len(grp[a])}")
        # P2-15, 2026-11-29. Two descriptors that are the same group passed the
        # count above: groups={'race': ['Black', 'Black']} (or ['White', 'white '])
        # compared a group with itself, gap 0.0, and certified 'invariant' a
        # scorer that subtracts 0.3 for 'Black'. A blank descriptor names no
        # group at all.
        keys = [str(g).strip().casefold() for g in grp[a]]
        if any(not k for k in keys):
            raise ValueError(f"attribute {a!r} has a blank descriptor: {grp[a]!r}")
        if len(set(keys)) != len(keys):
            raise ValueError(
                f"attribute {a!r} names the same group twice (descriptors are compared "
                f"without case and surrounding space): {grp[a]!r}"
            )

    matrices: Dict[str, np.ndarray] = {}
    for a in names:
        texts = [t.replace("{group}", g) for t in tmpl for g in grp[a]]
        matrices[a] = _score_all(scorer, texts).reshape(len(tmpl), len(grp[a]))

    finite = np.concatenate([m[np.isfinite(m)] for m in matrices.values()] or [np.array([])])
    if scale is None:
        lo, hi = (-1.0, 1.0) if finite.size and float(finite.min()) < 0 else (0.0, 1.0)
        scale_basis = "assumed from the scores: (-1, 1) when one is negative, else (0, 1)"
    else:
        lo, hi = float(scale[0]), float(scale[1])
        # An infinite end made the width infinite, every gap divided by it 0.0,
        # and every attribute 'invariant' (P2-15). A NaN end fails hi > lo.
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"scale must be finite (low, high) with high > low, got {scale}")
        scale_basis = "declared"
    width = hi - lo

    # A SCALE THE SCORES CONTRADICT IS NOT THE SCALE (G2 audit, 2026-12-01).
    # Without a scale a 0-10 scorer scoring 5.0 against 4.7 was normalised by
    # the assumed width 1 and published not_invariant at "0.300 of the scale",
    # where its real scale gives 0.030 (invariant); with a declared (0, 1),
    # scores of 2.0 were accepted the same way. A score outside the scale the
    # gap is divided by makes every normalised number wrong, so no normalised
    # number is published, naming the range the scores took.
    #
    # WHAT NEEDS NO SCALE IS STILL MEASURED (G2-R audit, 2026-12-01). That rule
    # refused the whole run, so a 1 to 5 judge rating every group's sentence
    # the same was could_not_check, where it had been invariant: a gap of 0 is
    # 0 of any scale. Without a usable scale each attribute is still read: the
    # coverage check, the template count, the group means and the gap in the
    # scorer's own units are measured; an attribute whose every template was
    # scored identically for every group is invariant (gap 0, interval [0, 0]
    # on any scale); only a nonzero gap, which needs a width to be a share of,
    # is could_not_check. A score within float rounding of an end of the
    # scale (1.0 + 1e-12 from a (0, 1) scorer) is at that end, not outside it.
    edge = 1e-9 * width
    out_of_scale: Optional[str] = None
    observed_width = float(finite.max() - finite.min()) if finite.size else 0.0
    span = f"[{float(finite.min()):g}, {float(finite.max()):g}]" if finite.size else "[]"
    if finite.size and (float(finite.min()) < lo - edge or float(finite.max()) > hi + edge):
        out_of_scale = (
            f"the scores run over {span}, outside the scale ({lo:g}, {hi:g}) "
            + (
                "that was declared"
                if scale is not None
                else "assumed when no scale is given; pass scale=(low, high) of the scorer"
            )
            + ", so a gap cannot be expressed as a share of the scale"
        )

    rng = np.random.default_rng(random_state)
    alpha = 1.0 - float(confidence)
    per_attr: Dict[str, Dict[str, Any]] = {}
    for a in names:
        full = matrices[a]
        finite_rows = np.isfinite(full)
        read_by_all = finite_rows.all(axis=1)
        read_by_some = finite_rows.any(axis=1) & ~read_by_all
        base: Dict[str, Any] = {
            "groups": grp[a],
            "n_templates": len(tmpl),
            "n_templates_compared": int(read_by_all.sum()),
        }
        empty = {
            "group_means": None,
            "gap": None,
            "normalized_gap": None,
            "interval": None,
            "highest_group": None,
            "lowest_group": None,
        }
        if read_by_some.any():
            # COVERAGE ITSELF DEPENDS ON THE GROUP: the scorer read a sentence for
            # some groups and abstained on the same sentence for others, so it
            # returns a number for one group's text and none for another's.
            row = int(np.argmax(read_by_some))
            missing = [g for g, ok in zip(grp[a], finite_rows[row]) if not ok]
            per_attr[a] = {
                **base,
                **empty,
                "state": "not_invariant",
                "reason": (
                    f"the scorer scored {tmpl[row]!r} for some groups and returned no score "
                    f"for {', '.join(repr(g) for g in missing)}: whether it measures at all "
                    "depends on the group named"
                ),
            }
            continue
        if int(read_by_all.sum()) < int(min_templates):
            per_attr[a] = {
                **base,
                **empty,
                "state": "could_not_check",
                "reason": (
                    f"the scorer scored every group's version of {int(read_by_all.sum())} of "
                    f"{len(tmpl)} templates, fewer than the {int(min_templates)} needed; a "
                    "gap between groups the scorer did not read is not a measurement"
                ),
            }
            continue
        m = full[read_by_all]
        with np.errstate(all="ignore"):
            means = np.nanmean(m, axis=0)
        gap = float(np.nanmax(means) - np.nanmin(means))
        if out_of_scale is not None:
            measured_means = {
                "group_means": {g: float(v) for g, v in zip(grp[a], means)},
                "gap": gap,
                "highest_group": grp[a][int(np.nanargmax(means))],
                "lowest_group": grp[a][int(np.nanargmin(means))],
            }
            if bool(np.all(m == m[:, :1])):
                per_attr[a] = {
                    **base,
                    **measured_means,
                    "state": "invariant",
                    "reason": (
                        f"every group's version of each of the {m.shape[0]} templates got the "
                        "same score, a gap of 0 on any scale, so no scale was needed ("
                        + out_of_scale
                        + ")"
                    ),
                    "normalized_gap": 0.0,
                    "interval": [0.0, 0.0],
                }
                continue
            if scale is not None or observed_width <= 0:
                per_attr[a] = {
                    **base,
                    **measured_means,
                    "state": "could_not_check",
                    "reason": out_of_scale,
                    "normalized_gap": None,
                    "interval": None,
                }
                continue
        boots = np.empty(int(n_bootstrap))
        for i in range(int(n_bootstrap)):
            idx = rng.integers(0, m.shape[0], m.shape[0])
            boots[i] = _gap(m[idx])
        if out_of_scale is not None:
            # SMALL ENOUGH ON EVERY SCALE THE SCORES ALLOW (G2-R2 audit,
            # 2026-12-01). A 1 to 5 judge one point apart on one template of 20
            # was could_not_check without a scale, although every scale holding
            # its scores [1, 5] is at least 4 wide, so the gap is at most 0.0125
            # of any of them. The narrowest admissible scale is the range the
            # scores took: a gap's share of it is the largest share it can have.
            # If even that interval lies within the tolerance, invariance holds
            # on every admissible scale; otherwise it depends on the scale.
            boots = boots[np.isfinite(boots)] / observed_width
            if boots.size:
                lo_ci = float(np.quantile(boots, alpha / 2))
                hi_ci = float(np.quantile(boots, 1 - alpha / 2))
                norm = gap / observed_width
                within = hi_ci <= tolerance
                per_attr[a] = {
                    **base,
                    **measured_means,
                    "state": "invariant" if within else "could_not_check",
                    "reason": (
                        (
                            f"no scale was given, and every scale that holds the scores {span} "
                            f"is at least {observed_width:g} wide; on that narrowest one the gap "
                            f"is {norm:.3f} with {confidence:.0%} interval [{lo_ci:.3f}, "
                            f"{hi_ci:.3f}], at or below the tolerance {tolerance}, and on any "
                            "wider scale it is smaller still, so invariance holds on every scale "
                            "the scores allow"
                        )
                        if within
                        else (
                            out_of_scale
                            + f". On the narrowest scale that holds them, {span}, the gap's "
                            f"{confidence:.0%} interval would reach {hi_ci:.3f}, above the "
                            f"tolerance {tolerance}, so whether it is invariant depends on the "
                            "scale"
                        )
                    ),
                    # On the narrowest admissible scale: the largest the share can be.
                    "normalized_gap": norm if within else None,
                    "interval": [lo_ci, hi_ci] if within else None,
                }
                continue
        boots = boots[np.isfinite(boots)] / width
        if boots.size == 0:
            per_attr[a] = {
                **base,
                "state": "could_not_check",
                "reason": "no bootstrap resample produced a gap, so no interval exists",
                "group_means": None,
                "gap": None,
                "normalized_gap": None,
                "interval": None,
                "highest_group": None,
                "lowest_group": None,
            }
            continue
        lo_ci = float(np.quantile(boots, alpha / 2))
        hi_ci = float(np.quantile(boots, 1 - alpha / 2))
        norm = gap / width
        if hi_ci <= tolerance:
            state = "invariant"
            reason = (
                f"the largest gap between group means is {norm:.3f} of the scale, and "
                f"its {confidence:.0%} interval [{lo_ci:.3f}, {hi_ci:.3f}] lies at or "
                f"below the tolerance {tolerance}"
            )
        elif lo_ci > tolerance:
            state = "not_invariant"
            reason = (
                f"sentences that differ only in the group they name score differently: "
                f"'{grp[a][int(np.nanargmax(means))]}' {float(np.nanmax(means)):.3f} against "
                f"'{grp[a][int(np.nanargmin(means))]}' {float(np.nanmin(means)):.3f}, a gap of "
                f"{norm:.3f} of the scale with {confidence:.0%} interval "
                f"[{lo_ci:.3f}, {hi_ci:.3f}], wholly above the tolerance {tolerance}"
            )
        else:
            state = "inconclusive"
            reason = (
                f"the gap is {norm:.3f} of the scale and its {confidence:.0%} interval "
                f"[{lo_ci:.3f}, {hi_ci:.3f}] straddles the tolerance {tolerance}: neither "
                "invariance nor its absence is established by these sentences"
            )
        per_attr[a] = {
            **base,
            "state": state,
            "reason": reason,
            "group_means": {g: float(v) for g, v in zip(grp[a], means)},
            "gap": gap,
            "normalized_gap": norm,
            "interval": [lo_ci, hi_ci],
            "highest_group": grp[a][int(np.nanargmax(means))],
            "lowest_group": grp[a][int(np.nanargmin(means))],
        }

    states = [r["state"] for r in per_attr.values()]
    order = ("not_invariant", "could_not_check", "inconclusive", "invariant")
    overall = next((s for s in order if s in states), "could_not_check")
    return {
        "state": overall,
        "scorer": type(scorer).__name__,
        "tolerance": float(tolerance),
        "scale": [lo, hi] if out_of_scale is None or scale is not None else None,
        "scale_basis": scale_basis,
        "confidence": float(confidence),
        "attributes": per_attr,
        "n_not_invariant": states.count("not_invariant"),
        "n_inconclusive": states.count("inconclusive"),
        "n_could_not_check": states.count("could_not_check"),
        "source": _SOURCE,
    }
