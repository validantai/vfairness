"""A measured coverage shortfall is said where the interval is used (B2c, 2026-11-30).

Three small-sample regimes under-cover at a nominal 95% whatever construction is
used, and strict xfails pin the measured coverage. Each function now reads the data
it receives, and in that regime it warns and writes the coverage into its result.
These tests are the evidence the release gate requires before it lists such an xfail
as a DISCLOSED limitation instead of an open defect (scripts/release_gate.py, B2c):

* in the pinned regime, on the pinning test's own draws, the warning fires exactly
  on the samples an independent computation of the trigger selects, often enough
  that the regime is not left silent, and it carries the measured figure;
* on the healthy regimes the coverage tests prove adequate it stays silent, and the
  interval is still measured;
* the note survives ``to_dict`` and strict JSON, with null for a level nobody
  measured.

The thresholds are written out here rather than imported, so moving one in the
library turns these tests red instead of following it. The trigger is recomputed
with scipy (``stats.skew``, ``stats.kurtosis``), not with the library's helpers.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
from scipy import stats

from vfairness._coverage_limitations import COVERAGE_LIMITATIONS
from vfairness.evaluation.vfairness_metrics._statistics import (
    bootstrap_ci,
    stratified_bootstrap_ci,
)
from vfairness.llm.nondeterminism import NonDeterminismAnalyzer

REPS = 200


def _run(call):
    """(result, the coverage-limitation warnings it raised)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    notes = [w for w in caught if "so the data look like" in str(w.message)]
    return out, notes


def _check_note(message: str, key: str, construction: str) -> None:
    entry = COVERAGE_LIMITATIONS[key]
    figure = entry["coverage"][construction]
    assert f"{figure:.3f}" in message, message
    assert "nominal 0.95" in message and entry["regime"] in message, message


def _draws(dist: str, n: int, seed: int, reps: int = REPS):
    """The draws of tests/test_statistical_validity_coverage.py::_boot_mean_draw."""
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        if dist == "normal":
            yield rng.normal(0.0, 1.0, n)
        elif dist == "exp":
            yield rng.exponential(1.0, n)
        else:
            yield rng.binomial(1, float(dist), n).astype(float)


def _skewed_trigger(x: np.ndarray) -> bool:
    """Pinned design: at most 50 values, more than two distinct, |skewness| >= 1.0."""
    return bool(len(x) <= 50 and len(np.unique(x)) > 2 and abs(stats.skew(x)) >= 1.0)


def _rare_basic_trigger(x: np.ndarray, method: str) -> bool:
    """Pinned design: basic interval, 0/1 data, the rarer value at most 0.15 of rows."""
    binary = bool(np.all((x == 0) | (x == 1)))
    return bool(method == "basic" and binary and min(x.mean(), 1 - x.mean()) <= 0.15)


# --------------------------------------------------------------------------
# bootstrap_ci
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dist,n,method,key,floor",
    [
        ("exp", 30, "percentile", "bootstrap_ci.small_skewed_sample", 0.6),
        ("exp", 30, "basic", "bootstrap_ci.small_skewed_sample", 0.6),
        ("exp", 30, "bca", "bootstrap_ci.small_skewed_sample", 0.6),
        ("exp", 20, "percentile", "bootstrap_ci.small_skewed_sample", 0.5),
        ("exp", 50, "percentile", "bootstrap_ci.small_skewed_sample", 0.75),
        ("0.05", 100, "basic", "bootstrap_ci.basic_rare_binary", 0.95),
        ("0.1", 30, "basic", "bootstrap_ci.basic_rare_binary", 0.7),
    ],
)
def test_bootstrap_ci_warns_in_the_pinned_regimes(dist, n, method, key, floor):
    """The pins' draws (seed 20). Measured on 1,000 of them: 30 exponential draws trip
    the skewness trigger 76% of the time (65% at 20 rows, 88% at 50); 100 0/1 rows at
    a rate of 0.05 trip the rare-value trigger every time, 30 at 0.1 about 81%."""
    fired = measured = 0
    for i, x in enumerate(_draws(dist, n, 20)):
        r, notes = _run(
            lambda: bootstrap_ci(x, np.mean, n_bootstrap=99, method=method, random_state=i)
        )
        if not math.isfinite(r.lower_bound):
            continue  # an all-zero sample: refused before any coverage claim
        measured += 1
        want = _skewed_trigger(x) if "skewed" in key else _rare_basic_trigger(x, method)
        note = r.metadata.get("coverage_limitation")
        assert bool(notes) is want and (note is not None) is want, (i, stats.skew(x), notes)
        if want:
            fired += 1
            _check_note(str(notes[0].message), key, method)
            assert note["limitation"] == key and note["construction"] == method
            assert note["measured_coverage"] == pytest.approx(
                COVERAGE_LIMITATIONS[key]["coverage"][method]
            )
            assert note["note"] == str(notes[0].message)
    assert measured >= 0.9 * REPS
    assert fired >= floor * measured, (fired, measured)


@pytest.mark.parametrize(
    "dist,n,method,ceiling",
    [
        # The healthy cells of test_bootstrap_ci_covers_full (0.938, 0.936, 0.939,
        # 0.936, 0.959, 0.963): 30 normal draws trip the skewness trigger about 1
        # time in 40; the others never can.
        ("normal", 30, "percentile", 0.05),
        ("normal", 30, "bca", 0.05),
        ("exp", 100, "percentile", 0.0),
        ("exp", 100, "bca", 0.0),
        ("0.05", 100, "percentile", 0.0),
        ("0.3", 30, "percentile", 0.0),
        ("normal", 50, "basic", 0.01),
    ],
)
def test_bootstrap_ci_is_silent_on_the_healthy_controls(dist, n, method, ceiling):
    keys = {"bootstrap_ci.small_skewed_sample", "bootstrap_ci.basic_rare_binary"}
    fired = 0
    for i, x in enumerate(_draws(dist, n, 20)):
        r, notes = _run(
            lambda: bootstrap_ci(x, np.mean, n_bootstrap=99, method=method, random_state=i)
        )
        # Control of the control: the interval is still measured, except for the
        # all-zero samples a rate of 0.05 draws (0.95^100, about 1 in 170), refused.
        if np.ptp(x) == 0:
            assert math.isnan(r.lower_bound) and not notes
            continue
        assert math.isfinite(r.lower_bound) and r.lower_bound < r.upper_bound
        want = _skewed_trigger(x) or _rare_basic_trigger(x, method)
        assert bool(notes) is want, (i, notes)
        if notes:
            assert r.metadata["coverage_limitation"]["limitation"] in keys
            fired += 1
        else:
            assert "coverage_limitation" not in r.metadata
    assert fired <= ceiling * REPS, fired


def test_bootstrap_ci_through_row_indices_cannot_see_the_regime():
    """bootstrap_over_index hands bootstrap_ci row INDICES, whose skewness is 0: the
    regime is invisible there, which the docstring says. Pinned so the blind spot
    is a known one and not a surprise."""
    from vfairness.evaluation.vfairness_metrics._statistics import bootstrap_over_index

    x = next(_draws("exp", 30, 20))
    assert stats.skew(x) >= 1.0
    r, notes = _run(
        lambda: bootstrap_over_index(
            30, lambda idx: float(x[idx].mean()), n_bootstrap=99, random_state=0
        )
    )
    assert not notes and "coverage_limitation" not in r.metadata
    direct, notes = _run(lambda: bootstrap_ci(x, np.mean, n_bootstrap=99, random_state=0))
    assert (
        notes
        and direct.metadata["coverage_limitation"]["limitation"]
        == "bootstrap_ci.small_skewed_sample"
    )


# --------------------------------------------------------------------------
# stratified_bootstrap_ci
# --------------------------------------------------------------------------


def _gap(d, g):
    return float(np.mean(d[g == 0]) - np.mean(d[g == 1]))


def _strata(n0, n1, dist, seed, rate=0.1):
    """The draws of tests/test_statistical_validity_coverage.py::_strat_draw."""
    rng = np.random.default_rng(seed)
    g = np.array([0] * n0 + [1] * n1)
    for _ in range(REPS):
        if dist == "normal":
            d = np.concatenate([rng.normal(0, 1, n0), rng.normal(0, 1, n1)])
        elif dist == "exp":
            d = np.concatenate([rng.exponential(1, n0), rng.exponential(1, n1)])
        else:
            d = rng.binomial(1, rate, n0 + n1).astype(float)
        yield d, g


def _stratum_trigger(d: np.ndarray, g: np.ndarray) -> bool:
    """Pinned design: a 0/1 stratum of at most 40 rows, at most half the largest,
    holding at most 4 of its rarer value."""
    sizes = {k: int(np.sum(g == k)) for k in np.unique(g)}
    largest = max(sizes.values())
    for k, size in sizes.items():
        rows = d[g == k]
        if size <= 40 and size <= 0.5 * largest and np.all((rows == 0) | (rows == 1)):
            if min(rows.sum(), size - rows.sum()) <= 4:
                return True
    return False


@pytest.mark.parametrize("method", ["percentile", "basic"])
def test_stratified_bootstrap_ci_warns_on_a_rare_outcome_in_a_small_stratum(method):
    """The pin's draws (seed 21): strata of 100 and 30 rows, a 0/1 outcome at 0.1.
    Measured on 800 of them, the 30-row stratum holds at most 4 events 83% of the time."""
    key = "stratified_bootstrap_ci.rare_outcome_small_stratum"
    fired = measured = 0
    for i, (d, g) in enumerate(_strata(100, 30, "bern", 21)):
        r, notes = _run(
            lambda: stratified_bootstrap_ci(
                d, g, _gap, n_bootstrap=49, method=method, random_state=i
            )
        )
        if not math.isfinite(r.lower_bound):
            continue
        measured += 1
        want = _stratum_trigger(d, g)
        assert bool(notes) is want, (i, d[g == 1].sum(), notes)
        if want:
            fired += 1
            _check_note(str(notes[0].message), key, method)
            note = r.metadata["coverage_limitation"]
            assert note["limitation"] == key and note["evidence"]["stratum_rows"] == 30
            assert note["evidence"]["rare_value_count"] == int(
                min(d[g == 1].sum(), 30 - d[g == 1].sum())
            )
    assert measured >= 0.95 * REPS and fired >= 0.75 * measured, (fired, measured)


@pytest.mark.parametrize(
    "n0,n1,dist,rate,ceiling",
    [
        # The healthy cells of test_stratified_bootstrap_ci_covers_full: continuous
        # strata can never trip a 0/1 trigger.
        (30, 30, "normal", None, 0.0),
        (200, 40, "normal", None, 0.0),
        (30, 30, "exp", None, 0.0),
        # 0/1 controls measured for this change (800 samples, seed 21): a common
        # outcome beside the same strata covers 0.945; two strata of 30 at 0.1 cover
        # 0.956, 100 and 100 at 0.1 cover 0.940; 100 and 50 at 0.1 cover 0.948.
        (100, 30, "bern", 0.3, 0.05),
        (30, 30, "bern", 0.1, 0.0),
        (100, 100, "bern", 0.1, 0.0),
        (100, 50, "bern", 0.1, 0.0),
    ],
)
def test_stratified_bootstrap_ci_is_silent_on_the_healthy_controls(n0, n1, dist, rate, ceiling):
    key = "stratified_bootstrap_ci.rare_outcome_small_stratum"
    fired = 0
    for i, (d, g) in enumerate(_strata(n0, n1, dist, 21, rate or 0.1)):
        r, notes = _run(lambda: stratified_bootstrap_ci(d, g, _gap, n_bootstrap=49, random_state=i))
        assert bool(notes) is _stratum_trigger(d, g), (i, notes)
        if notes:
            assert r.metadata["coverage_limitation"]["limitation"] == key
            fired += 1
        else:
            assert "coverage_limitation" not in r.metadata
            if dist != "bern":
                assert math.isfinite(r.lower_bound) and r.lower_bound < r.upper_bound
    assert fired <= ceiling * REPS, fired


# --------------------------------------------------------------------------
# NonDeterminismAnalyzer.bootstrap_ci(statistic='std')
# --------------------------------------------------------------------------


def _runs(dist: str, n: int, seed: int):
    """The draws of tests/test_statistical_validity_coverage_2.py::_nd_draw."""
    rng = np.random.default_rng(seed)
    for _ in range(REPS):
        if dist == "normal":
            yield rng.normal(0.5, 0.1, n)
        elif dist == "lognormal":
            yield rng.lognormal(5.0, 0.5, n)
        else:
            yield rng.binomial(1, float(dist), n).astype(float)


def _kurtosis_trigger(x: np.ndarray) -> bool:
    """Pinned design: 5 to 100 non-0/1 runs with sample excess kurtosis >= 1.5."""
    binary = bool(np.all((x == 0) | (x == 1)))
    return bool(not binary and 5 <= len(x) <= 100 and stats.kurtosis(x) >= 1.5)


def test_spread_interval_warns_on_heavy_tailed_runs():
    """The pin's draws (seed 60): 25 lognormal runs. Measured on its 600 samples the
    trigger fires on 183 (30.5%). That is the regime said, not a flag on the misses:
    all 183 warned samples were covered (see the slow test below)."""
    key = "NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread"
    analyzer = NonDeterminismAnalyzer()
    fired = 0
    for i, x in enumerate(_runs("lognormal", 25, 60)):
        (lo, hi), notes = _run(lambda: analyzer.bootstrap_ci(x, statistic="std", random_state=i))
        assert math.isfinite(lo) and lo < hi
        assert bool(notes) is _kurtosis_trigger(x), (i, stats.kurtosis(x))
        if notes:
            fired += 1
            assert notes[0].category is RuntimeWarning
            _check_note(str(notes[0].message), key, "bonett")
    assert fired >= 0.25 * REPS, fired


@pytest.mark.parametrize(
    "dist,n,ceiling",
    # 25 normal runs: Bonett covers 0.955 (test_nondeterminism_bootstrap_ci_covers_a_spread)
    # and the trigger fires about 1 time in 35; 0/1 runs take the Jeffreys image.
    [("normal", 25, 0.05), ("normal", 100, 0.02), ("0.3", 25, 0.0)],
)
def test_spread_interval_is_silent_on_the_healthy_controls(dist, n, ceiling):
    key = "NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread"
    analyzer = NonDeterminismAnalyzer()
    fired = 0
    for i, x in enumerate(_runs(dist, n, 60)):
        (lo, hi), notes = _run(lambda: analyzer.bootstrap_ci(x, statistic="std", random_state=i))
        if dist != "0.3":
            assert math.isfinite(lo) and lo < hi
        assert bool(notes) is _kurtosis_trigger(x), (i, notes)
        fired += bool(notes)
        for note in notes:
            _check_note(str(note.message), key, "bonett")
    assert fired <= ceiling * REPS, fired


# --------------------------------------------------------------------------
# the result object and strict JSON
# --------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0.95, 0.90])
def test_the_note_survives_to_dict_and_strict_json(level):
    """Most callers suppress warnings, so the note has to live in the result too, and
    a figure measured at 0.95 is not a figure at 0.90: that field is null there."""
    x = next(x for x in _draws("exp", 30, 20) if _skewed_trigger(x))
    d, g = next((d, g) for d, g in _strata(100, 30, "bern", 21) if _stratum_trigger(d, g))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = [
            bootstrap_ci(x, np.mean, n_bootstrap=99, confidence_level=level, random_state=0),
            stratified_bootstrap_ci(
                d, g, _gap, n_bootstrap=49, confidence_level=level, random_state=0
            ),
        ]
    for r in results:
        payload = json.loads(json.dumps(r.to_dict(), allow_nan=False))
        note = payload["metadata"]["coverage_limitation"]
        assert note == json.loads(json.dumps(r.metadata["coverage_limitation"]))
        assert note["nominal_level"] == pytest.approx(0.95)
        assert note["requested_level"] == pytest.approx(level)
        if level == 0.95:
            assert note["coverage_at_requested_level"] == pytest.approx(note["measured_coverage"])
            assert "coverage at that level was not measured" not in note["note"]
        else:
            assert note["coverage_at_requested_level"] is None
            assert "coverage at that level was not measured" in note["note"]


# --------------------------------------------------------------------------
# what the warning is NOT: a flag on the individual interval that missed
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_warning_states_the_regime_not_which_interval_missed():
    """The blind spot every note states, measured on the pins' own draws: a skewed or
    heavy-tailed sample whose tail was not drawn looks light, gets no warning, and is
    the one the interval misses. 25 lognormal runs (600, seed 60): all 183 warned
    samples covered, 0.839 among the 417 silent ones. 30 exponential draws (1,000,
    seed 20, percentile): 0.931 among the warned, 0.860 among the silent."""
    analyzer = NonDeterminismAnalyzer()
    truth = math.sqrt((math.exp(0.25) - 1) * math.exp(2 * 5.0 + 0.25))
    rng = np.random.default_rng(60)
    hit = {True: [], False: []}
    for i in range(600):
        x = rng.lognormal(5.0, 0.5, 25)
        (lo, hi), notes = _run(lambda: analyzer.bootstrap_ci(x, statistic="std", random_state=i))
        hit[bool(notes)].append(lo <= truth <= hi)
    assert len(hit[True]) == 183 and all(hit[True])
    assert np.mean(hit[False]) == pytest.approx(0.839, abs=0.0015)

    hit = {True: [], False: []}
    for i, x in enumerate(_draws("exp", 30, 20, reps=1000)):
        r, notes = _run(lambda: bootstrap_ci(x, np.mean, n_bootstrap=999, random_state=i))
        hit[bool(notes)].append(r.lower_bound <= 1.0 <= r.upper_bound)
    assert np.mean(hit[True]) == pytest.approx(0.931, abs=0.0015)
    assert np.mean(hit[False]) == pytest.approx(0.860, abs=0.0015)
