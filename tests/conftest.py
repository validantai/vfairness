"""Shared fixtures.

status_with_every_state: the published status data with every state populated.

Added 2026-10-01, when the last NOT CHECKED unit was examined and FIX PENDING had
already been empty since 2026-09-27. Several tests proved that the status API and
the rendered badges keep the three states apart by borrowing a live example of
each state from the ledger. Once a state empties there is nothing to borrow, and
the right response is not to keep a unit unexamined so a test has an example: it
is to give those tests their own. This copies the shipped status payload, sets
real units to NOT CHECKED and FIX PENDING, recounts, and installs the copy as the
status module's cache for the duration of one test.

Generated files first, and a stale one ends the run (2026-11-25).

A test marked `generated_file` compares a committed file (the published
statistics, the planted-bias results, the capability ledger, the search index)
with what its generator would write from the tree as it is now. Such a test
fails whenever another change lands first, because the file then describes an
older tree. The fix is always to run the generator and push again, which runs
the whole suite again anyway. Those tests used to run where they fell in the
alphabet, so a stale file was reported after 30 to 55 minutes with the rest of
the suite measured for nothing. Now they run first, and if one fails the run
stops after the last of them, so every stale file is named in a minute or two.
Set VFAIRNESS_RUN_PAST_STALE=1 to run the rest of the suite anyway.

Under pytest-xdist (`pytest -n auto`) each worker runs its own share of the
tests, and the generated-file checks land on the first worker. When that worker
stops, xdist still lets every other worker finish the tests already handed to
it, about an eighth of the suite on two workers. So the worker that found a
stale file also leaves a marker file in a folder the controller made for this
run, and every other worker stops after its current test once it sees it.

One thread per xdist worker (2026-11-26). scikit-learn's histogram gradient
boosting, torch and the BLAS libraries each start a thread per CPU, and their
OpenMP threads spin while they wait. With one such pool in every worker the
machine ran many times more busy threads than it has CPUs: a Pulse test that
takes seconds in one process took 232 s and then more than five minutes, and a
six-worker run stopped making progress at 42% of the suite. The workers are the
parallelism, so each one gets a single thread unless the variable is set.
"""

from __future__ import annotations

import collections
import copy
import importlib
import os
import shutil
import sys
import tempfile

import pytest

_STALE: list[str] = []


def _generated(item) -> bool:
    return item.get_closest_marker("generated_file") is not None


def pytest_collection_modifyitems(config, items):
    """Move the generated-file checks to the front, keeping every other order."""
    first = [i for i in items if _generated(i)]
    if first:
        items[:] = first + [i for i in items if not _generated(i)]


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.failed and _generated(item) and item.nodeid not in _STALE:
        _STALE.append(item.nodeid)
    return report


def _stop_message(count: str) -> str:
    return (
        f"{count} generated file check(s) failed, so the rest of the suite "
        "was not run: regenerate the files they name, commit, and push again "
        "(VFAIRNESS_RUN_PAST_STALE=1 runs the rest anyway)"
    )


_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def pytest_configure(config):
    """pytest-xdist controller: workers inherit this environment when they start,
    before they import numpy, scikit-learn or torch."""
    parallel = config.pluginmanager.hasplugin("xdist") and config.getoption("numprocesses", None)
    if parallel and not hasattr(config, "workerinput"):
        for variable in _THREAD_VARIABLES:
            os.environ.setdefault(variable, "1")


_STOP_DIR = pytest.StashKey[str]()


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """pytest-xdist controller: give every worker the same stop-marker path."""
    config = node.config
    if _STOP_DIR not in config.stash:
        config.stash[_STOP_DIR] = tempfile.mkdtemp(prefix="vfairness-stale-")
    node.workerinput["vfairness_stale_marker"] = os.path.join(config.stash[_STOP_DIR], "stale")


def pytest_unconfigure(config):
    folder = config.stash.get(_STOP_DIR, None)
    if folder:
        shutil.rmtree(folder, ignore_errors=True)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    result = yield
    if os.environ.get("VFAIRNESS_RUN_PAST_STALE"):
        return result
    session = item.session
    marker = getattr(item.config, "workerinput", {}).get("vfairness_stale_marker")
    # Never stop between two generated-file checks, so each stale file is named.
    if nextitem is not None and _generated(nextitem):
        return result
    if _STALE:
        session.shouldfail = _stop_message(str(len(_STALE)))
        if marker:
            with open(marker, "w", encoding="utf-8") as handle:
                handle.write(str(len(_STALE)))
    elif marker and os.path.exists(marker):
        with open(marker, encoding="utf-8") as handle:
            session.shouldfail = _stop_message(handle.read().strip() or "some")
    return result


@pytest.fixture(autouse=True)
def _fresh_sidecar_outcomes(monkeypatch):
    """Each test starts with no sidecar requests counted (2026-12-03).

    scorer_status grades a sidecar rung by the requests it answered and failed in
    this process (vfairness.llm.scorers._sidecar_outcomes, G2-09). A test that
    scores through a stand-in bridge that fails left its failures there, and a later
    test on the same worker that expects a live rung graded "production" read
    "placeholder": two runs of the suite on main failed
    test_control_a_live_sidecar_is_still_graded_production after
    test_no_aggregator_fabricates_a_verdict.py had run on that worker. Patched only
    once the module is loaded, so a test that never loads it pays nothing.
    """
    scorers = sys.modules.get("vfairness.llm.scorers")
    if scorers is not None:
        monkeypatch.setattr(scorers, "_sidecar_outcomes", {})
    yield


INJECTED_STATES = {
    "vfairness.preprocessing.feature_engineering.transformers.finite_or_nan": "NOT CHECKED",
    "vfairness.xai.explainers.base.prediction_fn_available": "NOT CHECKED",
    "vfairness.operations.reporting.store.MetricsStore.window_now": "FIX PENDING",
}


@pytest.fixture
def status_with_every_state(monkeypatch):
    status_module = importlib.import_module("vfairness.status")
    status_module._cache = None
    data = copy.deepcopy(status_module._load())
    for unit, state in INJECTED_STATES.items():
        assert unit in data["states_by_unit"], f"the injected unit {unit} no longer exists"
        data["states_by_unit"][unit] = state
    data["counts"] = dict(collections.Counter(data["states_by_unit"].values()))
    monkeypatch.setattr(status_module, "_cache", data)
    yield data
    status_module._cache = None
