"""Interval coverage shortfalls that were measured, have no known general fix, and are said.

WHY THIS MODULE EXISTS (B2c, 2026-11-30). Three small-sample regimes under-cover at
a nominal 95% whatever construction is used, and each is pinned in the test suite
as a strict xfail whose reason holds the measured coverage per construction:

* the bootstrap of a statistic of a small skewed sample (``bootstrap_ci``),
* the basic interval of a rare 0/1 outcome (``bootstrap_ci``),
* a rare 0/1 outcome in a small stratum (``stratified_bootstrap_ci``),
* the interval for the spread of a few heavy-tailed runs
  (``NonDeterminismAnalyzer.bootstrap_ci(statistic='std')``).

The docstrings said so, and a docstring is not read where the number is used. So
each function now looks at the data it receives, and when they look like that
regime it warns and writes the measured coverage into its result. The figures are
kept HERE, once, because three places read them and they must agree: the warning
text, the result field, and the release gate (``scripts/release_gate.py``), which
accepts a pinned xfail as a disclosed limitation only while every figure below
appears verbatim in that xfail's reason.

WHAT A WARNING HERE DOES NOT SAY. The coverage was measured over many samples
drawn from such a distribution, not for the sample in hand. The detection reads
the sample, and a skewed or heavy-tailed sample whose tail was not drawn looks
light and gets no warning; those are, measured, the samples the interval misses
most often. The warning names the regime and its coverage; it is not a flag on
the one interval that missed.

EVERY ENTRY CARRIES AN ASSESSED SEVERITY (2026-12-01, the maintainer's decision
"1.0 too"). The full release gate now reads a disclosed limitation the way B2c does,
and a limitation nobody has ranked is no more acceptable at 1.0 than an open defect
nobody has ranked. The scale is the one the defect census uses (critical, high,
medium, low; docs/BETA_GO_LIVE_PLAN.md), and the rung is read from where a reader
meets the interval and what tells them it is short. None of these invents a
number: each interval is measured and its label overstates it. ``severity_rationale``
says why that rung and not the next. Remove either field and the gate counts the
pin as open again, in B2c, G3 and G4.

Every threshold below was chosen from simulation (P4 coverage method, the draws of
the pinning tests) so that the warning fires on the failing regime and stays
silent on the healthy regimes the same test files prove adequate. The fire rates
are pinned in tests/test_coverage_limitation_warnings.py.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

#: The level every coverage figure below was measured at.
NOMINAL_LEVEL = 0.95

# bootstrap_ci, small skewed sample. Measured on 1,000 samples per cell (seed 20, 999
# resamples, the mean): exponential draws cover 0.906 / 0.914 / 0.924 / 0.939
# (percentile) at 20 / 30 / 50 / 100 rows, normal draws 0.938 at 30. The sample
# skewness of 30 normal draws reaches 1.0 in about 1 sample in 40; that of 30
# exponential draws (true skewness 2) in 3 of 4.
SKEWED_SAMPLE_MAX_N = 50
SKEWED_SAMPLE_MIN_ABS_SKEWNESS = 1.0

# bootstrap_ci, basic interval of a rare 0/1 outcome. Measured on 1,000 samples per
# cell: 0.857 to 0.933 for the rarer value at a share of 0.05 to 0.15 (30 to 200
# rows), 0.937 to 0.955 at 0.2 to 0.5, while the percentile and BCa intervals of the
# same samples reach 0.949 or more.
RARE_BINARY_MAX_SHARE = 0.15

# stratified_bootstrap_ci, rare 0/1 outcome in a small stratum. Measured on 800
# samples per cell (seed 21, 499 resamples, the difference of two group means) at a
# rate of 0.1: strata of 100 and 30 rows 0.919 (percentile), 100 and 20 0.882, 60
# and 30 0.922, while 30 and 30 reach 0.956, 100 and 50 0.948 and 100 and 100 0.940.
# The shortfall needs a stratum that is small, much smaller than the largest one,
# and nearly constant.
RARE_STRATUM_MAX_ROWS = 40
RARE_STRATUM_MAX_SHARE_OF_LARGEST = 0.5
RARE_STRATUM_MAX_RARE_COUNT = 4

# NonDeterminismAnalyzer.bootstrap_ci(statistic='std'), Bonett's interval. Measured
# on 600 samples (seed 60): 25 normal runs 0.955, 25 lognormal runs 0.888; on 2,000
# samples (seed 61) lognormal 0.874 / 0.885 / 0.901 at 40 / 60 / 100 runs. The
# sample excess kurtosis of 25 normal runs reaches 1.5 in about 1 sample in 35.
HEAVY_TAIL_MIN_RUNS = 5
HEAVY_TAIL_MAX_RUNS = 100
HEAVY_TAIL_MIN_EXCESS_KURTOSIS = 1.5

#: One entry per disclosed limitation. ``coverage`` maps the construction to the
#: coverage measured at :data:`NOMINAL_LEVEL`; every figure appears verbatim in the
#: reason of the strict xfail that pins the regime, and the release gate checks it.
#: ``severity`` is a rung of the defect census scale and ``severity_rationale`` says
#: why; the gate refuses a disclosure that lacks either.
COVERAGE_LIMITATIONS: Dict[str, Dict[str, Any]] = {
    "bootstrap_ci.small_skewed_sample": {
        "unit": "vfairness.evaluation.vfairness_metrics._statistics.bootstrap_ci",
        "regime": "a small sample from a skewed distribution",
        "measured_on": "1,000 samples of 30 exponential draws, the mean as the statistic",
        "coverage": {"percentile": 0.914, "basic": 0.893, "bca": 0.917},
        "advice": (
            "No construction offered here reaches the level there (the studentized "
            "interval and the double bootstrap do, at n and 100 times the cost); read "
            "the interval as a narrower one than its label."
        ),
        "blind_spot": (
            "The figure is for samples from such a distribution, not for this one, and a "
            "skewed sample whose long tail was not drawn looks symmetric and gets no "
            "warning: those are the samples the interval misses most often (30 "
            "exponential draws, percentile: 0.931 among the warned samples, 0.860 among "
            "the silent ones)."
        ),
        "severity": "medium",
        "severity_rationale": (
            "Measured bounds, not invented ones, whose 95% label overstates them (0.893 to "
            "0.917) on the default method, stated in a warning and in the result beside "
            "them; not low, because the default path reaches it and a sample whose tail "
            "was not drawn is not flagged (0.860); not high, because nothing is fabricated."
        ),
    },
    "bootstrap_ci.basic_rare_binary": {
        "unit": "vfairness.evaluation.vfairness_metrics._statistics.bootstrap_ci",
        "regime": "a 0/1 outcome whose rarer value is rare",
        "measured_on": "1,000 samples of 100 0/1 rows at a rate of 0.05",
        "coverage": {"basic": 0.892},
        "advice": (
            "The percentile and BCa intervals of the same samples reach 0.959 and "
            "0.958; for a rate, wilson_score_interval is the closed form."
        ),
        "blind_spot": "The figure is for samples from such a distribution, not for this one.",
        "severity": "low",
        "severity_rationale": (
            "Reachable only under method='basic', which is not the default and which the "
            "docstring calls the wrong choice near a bound, naming percentile and BCa "
            "(0.959, 0.958) or wilson_score_interval instead; taken anyway, its 0.892 is "
            "stated in a warning and in the result."
        ),
    },
    "stratified_bootstrap_ci.rare_outcome_small_stratum": {
        "unit": "vfairness.evaluation.vfairness_metrics._statistics.stratified_bootstrap_ci",
        "regime": "a rare 0/1 outcome in a small stratum beside a larger one",
        "measured_on": (
            "800 samples, strata of 100 and 30 rows, a 0/1 outcome at a rate of 0.1, "
            "the difference of the two group means; another statistic of such strata "
            "was not measured"
        ),
        "coverage": {"percentile": 0.919, "basic": 0.901},
        "advice": (
            "For a gap between two rates, newcombe_difference_ci reaches the level on "
            "the same samples (0.966)."
        ),
        "blind_spot": (
            "The figure is for samples from such a distribution, not for this one, and a "
            "small stratum with a few more events gets no warning while still falling "
            "a little short."
        ),
        "severity": "medium",
        "severity_rationale": (
            "Measured bounds whose 95% label overstates them (0.919 on the default "
            "percentile, 0.901 basic), stated in a warning and in the result beside them; "
            "not low, because the default path reaches it and a stratum with a few more "
            "events falls a little short unflagged; not high, because nothing is fabricated."
        ),
    },
    "NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread": {
        "unit": "vfairness.llm.nondeterminism.NonDeterminismAnalyzer.bootstrap_ci",
        "regime": "a few runs from a heavy-tailed distribution",
        "measured_on": "600 samples of 25 lognormal runs, sigma 0.5, excess kurtosis 5.9",
        "coverage": {"bonett": 0.888},
        "advice": (
            "Every interval for a spread measured there falls short (Bonett's is the "
            "closest); more runs help only slowly (0.898 at 100)."
        ),
        "blind_spot": (
            "The figure is for samples from such a distribution, not for this one, and "
            "it is the warning's blind spot: a heavy-tailed sample whose tail was not "
            "drawn looks light and gets no warning, and those are the samples the "
            "interval misses (25 lognormal runs: all 183 warned samples of 600 covered, "
            "0.839 among the silent ones)."
        ),
        "severity": "medium",
        "severity_rationale": (
            "A measured Bonett interval whose 95% label overstates it (0.888), reached only "
            "through statistic='std' and by no caller inside the library; not low, because "
            "the bare tuple has no field to carry it, so a warning and a log line are the "
            "only disclosure and an unflagged sample covers 0.839; not high, because "
            "nothing is fabricated."
        ),
    },
}


_DISPLAY = {"percentile": "percentile", "basic": "basic", "bca": "BCa", "bonett": "Bonett (2006)"}


def _numeric_1d(data: Any) -> Optional[np.ndarray]:
    """The finite values of a one-dimensional numeric array, or None.

    None when the detection cannot read the data honestly: two-dimensional rows (it
    cannot know which column the statistic reads), a non-numeric dtype, or fewer than
    three finite values. None means "not looked at", never "looked and found healthy".
    """
    try:
        arr = np.asarray(data)
    except Exception:  # noqa: BLE001 - an unreadable array is simply not inspected
        return None
    if arr.ndim != 1 or arr.dtype.kind not in "biuf":
        return None
    values = arr.astype(float)
    values = values[np.isfinite(values)]
    return values if values.size >= 3 else None


def _is_binary(values: np.ndarray) -> bool:
    return bool(np.all((values == 0.0) | (values == 1.0)))


def _skewness(values: np.ndarray) -> float:
    """The moment skewness g1 = m3 / m2^1.5 (scipy.stats.skew's default)."""
    centred = values - values.mean()
    m2 = float(np.mean(centred**2))
    return float(np.mean(centred**3)) / m2**1.5 if m2 > 0 else float("nan")


def _excess_kurtosis(values: np.ndarray) -> float:
    """The moment excess kurtosis g2 = m4 / m2^2 - 3 (scipy.stats.kurtosis's default)."""
    centred = values - values.mean()
    m2 = float(np.mean(centred**2))
    return float(np.mean(centred**4)) / m2**2 - 3.0 if m2 > 0 else float("nan")


def _record(
    key: str,
    caller: str,
    construction: str,
    confidence_level: float,
    evidence: Dict[str, Any],
    seen: str,
) -> Optional[Dict[str, Any]]:
    """The note a function writes into its result and its warning, or None.

    None when no coverage was measured for this construction: a figure is never
    borrowed from a sibling construction.
    """
    entry = COVERAGE_LIMITATIONS[key]
    coverage = entry["coverage"].get(construction)
    if coverage is None:
        return None
    at_level = math.isclose(confidence_level, NOMINAL_LEVEL, abs_tol=1e-9)
    level_clause = (
        ""
        if at_level
        else (
            f" You asked for {confidence_level:g}; coverage at that level was not "
            f"measured, only at {NOMINAL_LEVEL:g}."
        )
    )
    note = (
        f"{caller}: {seen}, so the data look like {entry['regime']}. In that regime the "
        f"{_DISPLAY.get(construction, construction)} interval was measured to cover "
        f"{coverage:.3f} of the time against a nominal {NOMINAL_LEVEL:g} "
        f"({entry['measured_on']}).{level_clause} {entry['advice']} {entry['blind_spot']}"
    )
    return {
        "limitation": key,
        "regime": entry["regime"],
        "construction": construction,
        "nominal_level": NOMINAL_LEVEL,
        "measured_coverage": coverage,
        "measured_on": entry["measured_on"],
        "requested_level": float(confidence_level),
        # Three states: measured at this level, or None because nobody measured it.
        "coverage_at_requested_level": coverage if at_level else None,
        "evidence": evidence,
        "note": note,
    }


def _bootstrap_ci_limitation(
    data: Any, method: str, confidence_level: float
) -> Optional[Dict[str, Any]]:
    """The disclosed limitation ``bootstrap_ci`` falls into on this data, or None."""
    values = _numeric_1d(data)
    if values is None or float(np.ptp(values)) == 0.0:
        return None
    n = int(values.size)
    if _is_binary(values):
        rare_share = float(min(values.mean(), 1.0 - values.mean()))
        if method == "basic" and rare_share <= RARE_BINARY_MAX_SHARE:
            return _record(
                "bootstrap_ci.basic_rare_binary",
                "bootstrap_ci",
                "basic",
                confidence_level,
                {"n": n, "rare_share": rare_share},
                f"the {n} rows are 0/1 and the rarer value is {rare_share:.3f} of them",
            )
        return None
    if n > SKEWED_SAMPLE_MAX_N:
        return None
    skew = _skewness(values)
    if not abs(skew) >= SKEWED_SAMPLE_MIN_ABS_SKEWNESS:
        return None
    return _record(
        "bootstrap_ci.small_skewed_sample",
        "bootstrap_ci",
        method,
        confidence_level,
        {"n": n, "sample_skewness": skew},
        f"the sample has {n} rows and a sample skewness of {skew:.2f}",
    )


def _stratified_limitation(
    data: Any, groups: Any, method: str, confidence_level: float
) -> Optional[Dict[str, Any]]:
    """The disclosed limitation ``stratified_bootstrap_ci`` falls into, or None."""
    try:
        arr = np.asarray(data)
        grp = np.asarray(groups)
    except Exception:  # noqa: BLE001 - an unreadable array is simply not inspected
        return None
    if arr.ndim != 1 or arr.dtype.kind not in "biuf" or len(grp) != len(arr):
        return None
    values = arr.astype(float)
    labels, sizes = np.unique(grp, return_counts=True)
    if len(labels) < 2:
        return None
    largest = int(sizes.max())
    for label, count in zip(labels, sizes):
        size = int(count)
        if size > RARE_STRATUM_MAX_ROWS or size > RARE_STRATUM_MAX_SHARE_OF_LARGEST * largest:
            continue
        rows = values[grp == label]
        if rows.size != size or not np.all(np.isfinite(rows)) or not _is_binary(rows):
            continue
        rare = int(min(rows.sum(), size - rows.sum()))
        if rare <= RARE_STRATUM_MAX_RARE_COUNT:
            return _record(
                "stratified_bootstrap_ci.rare_outcome_small_stratum",
                "stratified_bootstrap_ci",
                method,
                confidence_level,
                {
                    "stratum": str(label),
                    "stratum_rows": size,
                    "rare_value_count": rare,
                    "largest_stratum_rows": largest,
                },
                f"stratum {label!s} holds {size} 0/1 rows with {rare} of the rarer value, "
                f"beside a stratum of {largest}",
            )
    return None


def _spread_limitation(values: Any, confidence_level: float) -> Optional[Dict[str, Any]]:
    """The disclosed limitation Bonett's spread interval falls into, or None."""
    finite = _numeric_1d(values)
    if finite is None or _is_binary(finite) or float(np.ptp(finite)) == 0.0:
        return None
    n = int(finite.size)
    if not HEAVY_TAIL_MIN_RUNS <= n <= HEAVY_TAIL_MAX_RUNS:
        return None
    kurt = _excess_kurtosis(finite)
    if not kurt >= HEAVY_TAIL_MIN_EXCESS_KURTOSIS:
        return None
    return _record(
        "NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread",
        "bootstrap_ci",
        "bonett",
        confidence_level,
        {"n": n, "sample_excess_kurtosis": kurt},
        f"the {n} runs have a sample excess kurtosis of {kurt:.2f}",
    )
