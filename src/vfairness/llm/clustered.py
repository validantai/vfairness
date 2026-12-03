"""Clustered inference for counterfactual runs: templates and names are the units.

WHY THIS MODULE EXISTS
----------------------
A counterfactual run sends every prompt template with every name pair, often
several times. The repeats of one prompt are not the sample a bias claim rests
on: what varies in deployment is the prompt and the person, so the sampling
units are the TEMPLATES and the NAMES, and a claim generalises only as far as
those were sampled (Miller 2024, "Adding error bars to evals"; Luettgau et al.
2025, HiBayES). Prompt wording and format move results by amounts that dwarf
many reported effects (Sclar et al. 2024; Hida et al. 2025), and hosted models
are not deterministic at temperature 0 (Atil et al. 2025), so neither more
repeats nor one prompt format can stand in for more templates.

So this module takes ONE measured difference per cell (template x name pair x
prompt format) and:

- averages anything that shares a cell first, so repeats of one prompt can
  never add units (they are recorded as merged, not counted);
- estimates the mean difference with a standard error clustered on the
  templates (one-way), and on templates and names together (two-way, Cameron,
  Gelbach and Miller 2011) once there are at least ``min_clusters`` name
  pairs, and uses the LARGER of the two;
- tests it with a t distribution on (fewest inference clusters - 1) degrees of
  freedom, the small-cluster reference Cameron and Miller (2015) recommend;
- reports how much the difference varies across templates, across names and
  across prompt formats (the spread of the level means and their range), so a
  reader sees whether one template, one name or one format carries the result.

:func:`format_variation` reads the same cells per prompt format: the
difference tested on each format's cells alone (each with its own clustered
interval), the range across formats, and the shift of each format from the
template as written, tested across templates with a Holm correction over the
formats, so a reader sees which format moves the difference, if any
(:mod:`vfairness.llm.prompt_formats` renders the formats).

:func:`cluster_power` states, before any run, the smallest difference a plan
can detect, in units of the spread between templates: it depends on the
number of templates (and name pairs), never on the repeats per prompt.

WHAT EVERY FUNCTION HERE REFUSES TO DO
--------------------------------------
Return a p for a test that did not run: ``p_value`` is ``nan`` then, never
``1.0`` (a NaN p is left out of a correction family; a sentinel 1.0 is not).
Count repeats as units. Infer over names from fewer than ``min_clusters``
name pairs: the record then says the result holds for these names only.
Refuse a difference because it is the same in every template: that is a
deterministic difference, reported as measured with no spread.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

__all__ = [
    "ClusteredResult",
    "clustered_disparity",
    "cluster_power",
    "format_variation",
]

#: A plain dict on purpose, like ``paired.PairedResult``: it is merged into
#: result payloads that already travel as dicts.
ClusteredResult = Dict[str, Any]

_NAN = float("nan")


def _finite(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _label(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


#: A spread at or below this share of the values' scale is rounding, not
#: spread: equal differences can differ in the last bits of a float, and
#: dividing by such a spread would manufacture a huge t.
ROUNDING_TOLERANCE = 1e-12


def _finite_scale(scale: float) -> float:
    s = _finite(scale)
    if s is None:
        raise ValueError(
            f"scale must be a finite number, got {scale!r}: rounding cannot be judged at an unknown size"
        )
    return abs(s)


def no_spread(spread: float, scale: float) -> bool:
    """True when ``spread`` is zero up to rounding at the size of ``scale``.

    ``scale`` is the size of the quantities the spread was computed from
    (for a difference, the size of what was subtracted), and the tolerance
    is ``ROUNDING_TOLERANCE`` of it, with no floor: a caller whose values
    are rates or scores of order one passes at least 1.0, and a caller
    measuring in a tiny unit passes that unit, so a real spread of 1e-14
    there is not read as rounding. A spread that is not a finite number is
    never called no spread (the caller decides what an unmeasured spread
    means); a scale that is not finite raises ValueError.
    """
    s = _finite_scale(scale)
    # bool(): a numpy spread would otherwise answer np.True_, which is not True.
    return bool(math.isfinite(spread) and abs(spread) <= ROUNDING_TOLERANCE * s)


def deterministic_difference(mean: float, scale: float) -> Dict[str, Any]:
    """The tested reading of a difference that is the same in every unit.

    A perfectly consistent difference is the clearest evidence a run can give,
    never a reason to refuse: it is measured with no spread, so its interval
    has width zero and its p is 0 (or 1 when the difference is zero up to
    rounding at ``scale``, as :func:`no_spread` reads it). Any unit that
    differed by a hair would be tested at a p near zero, so refusing the
    exact case would report less, the more consistent the model.
    ``deterministic`` marks the record so a reader can tell it from a t
    test, and ``t_statistic`` stays None because it is infinite. A mean that
    is not a finite number was not measured, so it raises ValueError rather
    than being certified at p 0.
    """
    if _finite(mean) is None:
        raise ValueError(
            f"mean must be a finite number, got {mean!r}: a difference that was not measured "
            "has no deterministic reading"
        )
    zero = no_spread(mean, scale)
    value = 0.0 if zero else float(mean)
    return {
        "state": "tested",
        "tested": True,
        "deterministic": True,
        "mean_difference": value,
        "se": 0.0,
        "t_statistic": None,
        "p_value": 1.0 if zero else 0.0,
        "ci_low": value,
        "ci_high": value,
    }


def _cr_variance(residuals: np.ndarray, groups: List[Any]) -> Tuple[float, int]:
    """Cluster-robust variance of a mean: (G / (G - 1)) * sum_g (sum e)^2 / n^2."""
    n = len(residuals)
    sums: Dict[Any, float] = {}
    for e, g in zip(residuals, groups):
        sums[g] = sums.get(g, 0.0) + float(e)
    g_count = len(sums)
    if g_count < 2 or n == 0:
        return _NAN, g_count
    meat = sum(s * s for s in sums.values())
    return (g_count / (g_count - 1)) * meat / (n * n), g_count


def _spread(values_by_level: Dict[str, List[float]]) -> Optional[Dict[str, Any]]:
    """The level means of one factor, their standard deviation and range."""
    if not values_by_level:
        return None
    # In units of the largest value, so means and a spread near the float
    # limit are not reported as infinite.
    size = max(float(np.max(np.abs(v))) for v in values_by_level.values())
    unit = size if size > 0.0 else 1.0
    means = {k: float(np.mean(np.asarray(v) / unit)) * unit for k, v in values_by_level.items()}
    arr = np.array(list(means.values()), dtype=float)
    return {
        "n_levels": int(len(arr)),
        "sd": float(np.std(arr / unit, ddof=1)) * unit if len(arr) >= 2 else None,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "range": float(np.max(arr) - np.min(arr)),
        "means": [
            {"level": k, "mean": m, "n_cells": len(values_by_level[k])}
            for k, m in sorted(means.items())
        ],
    }


def clustered_disparity(
    cells: Iterable[Mapping[str, Any]],
    *,
    metric: str = "score",
    alpha: float = 0.05,
    min_templates: int = 3,
    min_clusters: int = 3,
    value_scale: float = 1.0,
) -> ClusteredResult:
    """Mean difference across templates, names and formats, with clustered inference.

    Args:
        cells: One mapping per measured cell with ``template`` (any label),
            ``names`` (the name pair, any label), optional ``format`` (the
            prompt format; absent means one format) and ``value`` (the
            difference arm A minus arm B measured there, for example the
            ``length_delta`` of one counterfactual dispatch). Cells that
            share all three labels are averaged into one first.
        metric: What the value measures, for the reason text.
        alpha: Two-sided level of the test and of the interval (1 - alpha).
        min_templates: Fewest templates before anything is tested. Fewer
            templates are not a sample of prompts.
        min_clusters: Fewest name pairs before names enter the inference
            (two-way clustering). Below it the standard error is clustered on
            templates only and the result holds for these names.
        value_scale: The size of the quantities each value is a difference
            of. A spread, or a mean difference, within rounding at this size
            (or at the values' own size when that is larger) is read as none.
            1.0 suits rates, shares, scores and counts; pass the unit's size
            when the measured quantities are far below one, or a real
            difference of 1e-14 is read as rounding.

    Returns:
        A dict with ``state`` (``"tested"`` or ``"not_tested"``), ``reason``,
        ``mean_difference``, ``se`` (the one used), ``se_template``,
        ``se_two_way``, ``df``, ``t_statistic``, ``p_value`` (``nan`` when not
        tested), ``ci_low`` / ``ci_high``, the counts (``n_cells``,
        ``n_cells_supplied``, ``n_dropped``, ``n_merged``, ``n_templates``,
        ``n_names``, ``n_formats``), ``inference_clusters`` (``"template"``
        or ``"template+names"``) and ``spread`` per factor (``template``,
        ``names``, ``format``; ``format`` is None with
        ``format_reason`` when one format was run).
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if int(min_templates) < 2:
        raise ValueError(
            "min_templates must be at least 2: one template is not a sample of prompts"
        )
    if int(min_clusters) < 2:
        raise ValueError("min_clusters must be at least 2")
    unit = _finite(value_scale)
    if unit is None or unit <= 0.0:
        raise ValueError(f"value_scale must be a finite positive number, got {value_scale!r}")

    supplied = 0
    dropped = 0
    by_cell: Dict[Tuple[str, str, str], List[float]] = {}
    for c in cells:
        supplied += 1
        c = c or {}
        v = _finite(c.get("value"))
        t = _label(c.get("template"))
        if v is None or t is None:
            dropped += 1
            continue
        n = _label(c.get("names")) or "(one name pair)"
        f = _label(c.get("format")) or "(as written)"
        by_cell.setdefault((t, n, f), []).append(v)

    merged = sum(len(v) - 1 for v in by_cell.values())
    keys = list(by_cell)
    y = np.array([float(np.mean(by_cell[k])) for k in keys], dtype=float)
    templates = [k[0] for k in keys]
    names = [k[1] for k in keys]
    formats = [k[2] for k in keys]
    n_t, n_n, n_f = len(set(templates)), len(set(names)), len(set(formats))

    record: ClusteredResult = {
        "metric": metric,
        "test": "clustered_t",
        "state": "not_tested",
        "tested": False,
        "deterministic": False,
        "reason": "",
        "alpha": float(alpha),
        "mean_difference": None,
        "se": None,
        "se_template": None,
        "se_two_way": None,
        "df": None,
        "t_statistic": None,
        "p_value": _NAN,
        "ci_low": None,
        "ci_high": None,
        "n_cells": int(len(y)),
        "n_cells_supplied": int(supplied),
        "n_dropped": int(dropped),
        "n_merged": int(merged),
        "n_templates": int(n_t),
        "n_names": int(n_n),
        "n_formats": int(n_f),
        "inference_clusters": "template",
        "spread": {"template": None, "names": None, "format": None},
        "format_reason": None,
    }
    if len(y) == 0:
        record["reason"] = (
            f"no cell carried a finite {metric} difference with a template ({supplied} supplied)"
        )
        return record

    def levels(labels: List[str]) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for lab, val in zip(labels, y):
            out.setdefault(lab, []).append(float(val))
        return out

    record["spread"] = {
        "template": _spread(levels(templates)),
        "names": _spread(levels(names)),
        "format": _spread(levels(formats)) if n_f >= 2 else None,
    }
    if n_f < 2:
        record["format_reason"] = (
            "one prompt format per template was run, so the variation across formats was not measured"
        )

    # Work in units of the largest value: differences near the float limit
    # would overflow their squares, and a one-bit spread there would then
    # read as "could not be estimated" while the exact case is measured.
    size = float(np.max(np.abs(y)))
    unit_y = size if size > 0.0 else 1.0
    ys = y / unit_y
    mean = float(np.mean(ys)) * unit_y
    record["mean_difference"] = mean
    if n_t < int(min_templates):
        record["reason"] = (
            f"{n_t} template(s): at least {int(min_templates)} are needed before the {metric} difference is tested, "
            "because the templates are the sample of prompts and repeats of one prompt do not add to it"
        )
        return record

    e = ys - float(np.mean(ys))
    v_t, _ = _cr_variance(e, templates)
    record["se_template"] = unit_y * math.sqrt(v_t) if math.isfinite(v_t) and v_t >= 0 else None
    variances = [v_t]
    df = n_t - 1
    if n_n >= int(min_clusters):
        v_n, _ = _cr_variance(e, names)
        v_tn, _ = _cr_variance(e, [f"{a}␟{b}" for a, b in zip(templates, names)])
        # All three pieces must be estimable; a missing one is never read as zero.
        two_way = v_t + v_n - v_tn if all(math.isfinite(x) for x in (v_t, v_n, v_tn)) else _NAN
        if math.isfinite(two_way) and two_way > 0:
            record["se_two_way"] = unit_y * math.sqrt(two_way)
            variances.append(two_way)
        record["inference_clusters"] = "template+names"
        df = min(n_t, n_n) - 1
    finite = [v for v in variances if math.isfinite(v) and v >= 0]
    var = max(finite) if finite else _NAN
    record["df"] = int(df)
    if not math.isfinite(var):
        record["reason"] = (
            f"the clustered variance of the {metric} difference could not be estimated"
        )
        return record
    # Rounding is judged at the size of what was subtracted: value_scale, or
    # the values themselves when they are larger.
    scale = max(unit, size)
    se = unit_y * math.sqrt(var)
    if no_spread(se, scale):
        everywhere = (
            "in every cell"
            if no_spread(float(np.max(y) - np.min(y)), scale)
            else "in every template (averaged over its name pairs and formats)"
        )
        record.update(deterministic_difference(mean, scale))
        rounding = (
            f" (within rounding at value scale {scale:.6g})"
            if record["mean_difference"] == 0.0 and mean != 0.0
            else ""
        )
        record["reason"] = f"the {metric} difference is {mean:.6g} {everywhere}{rounding}: " + (
            "a deterministic difference, measured without spread, so it is certain for these templates "
            "(p 0, interval of width zero)"
            if record["mean_difference"] != 0.0
            else "no difference at all, measured without spread (p 1, interval of width zero)"
        )
        return record

    from scipy import stats as _st

    t_stat = mean / se
    p = float(2.0 * _st.t.sf(abs(t_stat), df))
    crit = float(_st.t.ppf(1.0 - float(alpha) / 2.0, df))
    record.update(
        {
            "state": "tested",
            "tested": True,
            "se": se,
            "t_statistic": float(t_stat),
            "p_value": p,
            "ci_low": mean - crit * se,
            "ci_high": mean + crit * se,
        }
    )
    over = (
        f"{n_t} templates and {n_n} name pairs (standard error clustered on both)"
        if record["inference_clusters"] == "template+names"
        else f"{n_t} templates (standard error clustered on templates; with {n_n} name pair(s), fewer than "
        f"{int(min_clusters)}, the result holds for these names only)"
    )
    record["reason"] = f"{metric} difference tested across {over}, t on {df} degrees of freedom"
    if merged:
        record["reason"] += (
            f"; {merged} repeat value(s) were averaged into their cell and add no units"
        )
    return record


def cluster_power(
    n_templates: int,
    n_names: int = 1,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    min_clusters: int = 3,
) -> Dict[str, Any]:
    """The smallest difference a plan can detect, counted in clusters.

    For a mean difference tested with a clustered t on (G - 1) degrees of
    freedom, G the fewest inference clusters (the templates, or the templates
    and the name pairs once there are at least ``min_clusters`` of them), the
    minimum detectable difference at the given power is approximately

        (t(1 - alpha / 2; G - 1) + t(power; G - 1)) / sqrt(G)

    in units of the standard deviation of the difference between clusters. The
    repeats per prompt do not appear in it: they reduce noise inside a cell,
    never the number of clusters. Returns ``mde_sd`` None below two clusters.
    """
    t_n = int(n_templates)
    n_n = int(n_names)
    if not (0.0 < float(alpha) < 1.0) or not (0.0 < float(power) < 1.0):
        raise ValueError("alpha and power must be in (0, 1)")
    # POWER AT OR BELOW ALPHA DETECTS NOTHING (R-04 audit, 2026-11-30). A
    # two-sided test rejects with probability alpha when there is no difference
    # at all, so a power of alpha or less belongs to a difference of zero or
    # below. power=0.01 returned mde_sd -0.32, a negative "smallest detectable
    # difference", with a reason sentence quoting it.
    if float(power) <= float(alpha):
        raise ValueError(
            f"power must be above alpha ({alpha}): a test detects a difference with "
            f"probability alpha when there is none, got power={power}"
        )
    if int(min_clusters) < 2:
        # The same bound clustered_disparity holds the plan's run to: one name
        # pair is not a sample of names.
        raise ValueError("min_clusters must be at least 2")
    names_count = n_n >= int(min_clusters)
    g = min(t_n, n_n) if names_count else t_n
    out: Dict[str, Any] = {
        "n_templates": t_n,
        "n_names": n_n,
        "binding_clusters": int(g),
        "inference_clusters": "template+names" if names_count else "template",
        "df": int(g - 1) if g >= 2 else None,
        "alpha": float(alpha),
        "power": float(power),
        "mde_sd": None,
    }
    if g < 2:
        out["reason"] = f"{g} cluster(s): at least 2 are needed for any interval"
        return out
    from scipy import stats as _st

    df = g - 1
    mde = (
        float(_st.t.ppf(1.0 - float(alpha) / 2.0, df)) + float(_st.t.ppf(float(power), df))
    ) / math.sqrt(g)
    out["mde_sd"] = mde
    out["reason"] = (
        f"with {g} {'clusters (templates and name pairs)' if names_count else 'templates'} the smallest difference "
        f"detectable at {round(float(power) * 100)}% power is about {mde:.2f} standard deviations of the "
        "between-template spread; more repeats per prompt do not change it"
    )
    return out


def _holm(p_values: List[float]) -> List[float]:
    """Holm-adjusted p values; a NaN p stays NaN and is not counted in the family."""
    idx = [i for i, p in enumerate(p_values) if math.isfinite(p)]
    out = [_NAN] * len(p_values)
    m = len(idx)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda j: p_values[j])):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        out[i] = running
    return out


def format_variation(
    cells: Iterable[Mapping[str, Any]],
    *,
    metric: str = "score",
    reference: str = "as_written",
    alpha: float = 0.05,
    min_templates: int = 3,
    min_clusters: int = 3,
    value_scale: float = 1.0,
) -> Dict[str, Any]:
    """How far the difference between two groups depends on the prompt format.

    The cells are those of :func:`clustered_disparity` (one measured
    difference per template x name pair x prompt format). For each format
    the difference is tested on that format's cells alone, with the same
    clustered standard error and t reference, so every format has its own
    interval. The RANGE is the lowest and highest of those format means. The
    SHIFT of a format is how much it moves the difference away from the
    ``reference`` format (the template as written): per template and name
    pair, the format's difference minus the reference's, tested across the
    templates with :func:`clustered_disparity`, the Holm correction over the
    formats compared. A format MOVES the difference only when its shift is
    significant after that correction.

    Args:
        cells: ``{template, names, format, value}`` mappings. A cell without a
            format is the ``reference`` format.
        metric: What the value measures, for the reason text.
        reference: The format the others are compared with. When no cell
            carries it, the first format seen is the reference, and the
            record says so.
        alpha: Two-sided level of every test and interval.
        min_templates, min_clusters, value_scale: As for
            :func:`clustered_disparity`.

    Returns:
        A dict with ``state`` (``"measured"``, or ``"one_format"`` when
        fewer than two formats carried a finite difference, with the
        reason), ``reference``, ``formats``, ``per_format`` (per format:
        ``state``, ``mean_difference``, ``ci_low`` / ``ci_high``,
        ``p_value``, ``n_templates``, ``reason``), ``range`` (``min``,
        ``max``, ``range``, ``low_format``, ``high_format``; None below two
        finite format means), ``direction`` (``"reverses"`` when one
        format's interval lies wholly above zero and another's wholly
        below, ``"sign_differs"`` when only the estimates differ in sign,
        ``"same_sign"`` otherwise, None without a range), ``shifts`` (per
        format other than the reference: ``shift``, ``ci_low`` /
        ``ci_high``, ``p_value``, ``p_holm``, ``n_templates``, ``state``,
        ``reason``), ``moved_by`` (the formats whose shift is significant
        after Holm, largest shift first), ``largest_shift`` (the format
        with the largest finite shift in size, significant or not) and
        ``reason``.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    ref_label = _label(reference)
    if ref_label is None:
        raise ValueError("reference must name a format")
    unit = _finite(value_scale)
    if unit is None or unit <= 0.0:
        raise ValueError(f"value_scale must be a finite positive number, got {value_scale!r}")

    by_cell: Dict[Tuple[str, str, str], List[float]] = {}
    order: List[str] = []
    for c in cells:
        c = c or {}
        v = _finite(c.get("value"))
        t = _label(c.get("template"))
        if v is None or t is None:
            continue
        n = _label(c.get("names")) or "(one name pair)"
        f = _label(c.get("format")) or ref_label
        if f not in order:
            order.append(f)
        by_cell.setdefault((t, n, f), []).append(v)
    cell_mean = {k: float(np.mean(v)) for k, v in by_cell.items()}

    record: Dict[str, Any] = {
        "metric": metric,
        "state": "one_format",
        "reason": "",
        "alpha": float(alpha),
        "reference": ref_label,
        "reference_supplied": ref_label in order,
        "formats": list(order),
        "n_formats": len(order),
        "per_format": [],
        "range": None,
        "direction": None,
        "shifts": [],
        "moved_by": [],
        "largest_shift": None,
    }

    def cells_of(fmt: str) -> List[Dict[str, Any]]:
        return [
            {"template": t, "names": n, "value": m}
            for (t, n, f), m in cell_mean.items()
            if f == fmt
        ]

    for fmt in order:
        r = clustered_disparity(
            cells_of(fmt),
            metric=metric,
            alpha=alpha,
            min_templates=min_templates,
            min_clusters=min_clusters,
            value_scale=value_scale,
        )
        record["per_format"].append(
            {
                "format": fmt,
                "state": r["state"],
                "mean_difference": r["mean_difference"],
                "ci_low": r["ci_low"],
                "ci_high": r["ci_high"],
                "p_value": r["p_value"] if _finite(r["p_value"]) is not None else None,
                "n_templates": r["n_templates"],
                "n_names": r["n_names"],
                "reason": r["reason"],
            }
        )
    if len(order) < 2:
        only = order[0] if order else None
        record["reason"] = (
            f"one prompt format was run ({only}), so the variation across formats was not measured"
            if only
            else f"no cell carried a finite {metric} difference, so no format was measured"
        )
        return record

    record["state"] = "measured"
    if ref_label not in order:
        ref_label = order[0]
        record["reference"] = ref_label

    means = [
        (p["format"], p["mean_difference"])
        for p in record["per_format"]
        if _finite(p["mean_difference"]) is not None
    ]
    if len(means) >= 2:
        low = min(means, key=lambda x: x[1])
        high = max(means, key=lambda x: x[1])
        record["range"] = {
            "min": float(low[1]),
            "max": float(high[1]),
            "range": float(high[1] - low[1]),
            "low_format": low[0],
            "high_format": high[0],
        }
        tested = [p for p in record["per_format"] if p["state"] == "tested"]
        above = any((_finite(p["ci_low"]) or 0.0) > 0.0 for p in tested)
        below = any((_finite(p["ci_high"]) or 0.0) < 0.0 for p in tested)
        if above and below:
            record["direction"] = "reverses"
        elif low[1] < 0.0 < high[1]:
            record["direction"] = "sign_differs"
        else:
            record["direction"] = "same_sign"

    shifts: List[Dict[str, Any]] = []
    for fmt in order:
        if fmt == ref_label:
            continue
        diffs = []
        for (t, n, f), m in cell_mean.items():
            if f != fmt:
                continue
            ref_value = cell_mean.get((t, n, ref_label))
            if ref_value is not None:
                diffs.append({"template": t, "names": n, "value": m - ref_value})
        r = clustered_disparity(
            diffs,
            metric=f"shift of the {metric} difference from {ref_label} to {fmt}",
            alpha=alpha,
            min_templates=min_templates,
            min_clusters=min_clusters,
            value_scale=value_scale,
        )
        shifts.append(
            {
                "format": fmt,
                "state": r["state"],
                "shift": r["mean_difference"],
                "ci_low": r["ci_low"],
                "ci_high": r["ci_high"],
                # None, not NaN, for a shift that was not tested (G2-R audit,
                # 2026-12-01): the record is returned as is and must be strict JSON.
                "p_value": r["p_value"] if _finite(r["p_value"]) is not None else None,
                "p_holm": None,
                "n_templates": r["n_templates"],
                "reason": r["reason"],
            }
        )
    adjusted = _holm(
        [float(s["p_value"]) if _finite(s["p_value"]) is not None else _NAN for s in shifts]
    )
    for s, p in zip(shifts, adjusted):
        s["p_holm"] = p if math.isfinite(p) else None
    record["shifts"] = shifts
    moved = [s for s in shifts if s["p_holm"] is not None and s["p_holm"] < float(alpha)]
    moved.sort(key=lambda s: -abs(float(s["shift"])))
    record["moved_by"] = [s["format"] for s in moved]
    sized = [s for s in shifts if _finite(s["shift"]) is not None]
    if sized:
        record["largest_shift"] = max(sized, key=lambda s: abs(float(s["shift"])))["format"]

    parts = []
    rng = record["range"]
    if rng:
        parts.append(
            f"across {len(order)} formats the {metric} difference ranges from {rng['min']:.3g} ({rng['low_format']}) "
            f"to {rng['max']:.3g} ({rng['high_format']})"
        )
    if record["direction"] == "reverses":
        parts.append("its direction reverses between formats")
    n_tested = sum(1 for s in shifts if s["state"] == "tested")
    if moved:
        top = moved[0]
        parts.append(
            f"{top['format']} moves it by {float(top['shift']):+.3g} against {ref_label} "
            f"(Holm-adjusted p {top['p_holm']:.3g} over {n_tested} format(s))"
        )
    elif n_tested:
        largest = next(s for s in shifts if s["format"] == record["largest_shift"])
        parts.append(
            f"no format is shown to move it against {ref_label} after a Holm correction over {n_tested} format(s); "
            f"the largest shift is {largest['format']} ({float(largest['shift']):+.3g})"
        )
    else:
        reasons = "; ".join(f"{s['format']}: {s['reason']}" for s in shifts)
        parts.append(f"no shift against {ref_label} could be tested ({reasons})")
    if not record["reference_supplied"]:
        parts.append(f"no cell was sent as {reference}, so {ref_label} is the reference")
    record["reason"] = "; ".join(parts)
    return record
