"""The generated-file checks run first, and a stale file ends the run.

tests/conftest.py moves every test marked `generated_file` to the front of the
run and, when one of them fails, stops the suite after the last of them. Before
that, a stale published file was reported after 30 to 55 minutes of a suite
whose other results were thrown away, because the fix (regenerate, push again)
runs the whole suite again.

Each test drives a REAL inner pytest session with this repository's conftest,
because the behaviour is what a session runs and in which order, which calling
the hooks by hand would not show.
"""

import importlib
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = Path(__file__).resolve().parent / "conftest.py"

INI = """
[pytest]
markers =
    generated_file: a committed generated file against its generator
"""

# "test_a_" sorts before "test_z_", so without the reordering the plain tests would run first.
PLAIN = """
def test_one():
    pass

def test_two():
    pass
"""

STALE = """
import pytest

@pytest.mark.generated_file
def test_stale_file():
    assert False, "the file is stale"

@pytest.mark.generated_file
def test_fresh_file():
    pass
"""

FRESH = """
import pytest

@pytest.mark.generated_file
def test_fresh_file():
    pass
"""


def _run(pytester, generated_source, *args):
    pytester.makeini(INI)
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(test_a_plain=PLAIN, test_z_generated=generated_source)
    return pytester.runpytest_subprocess("-v", "-p", "no:cacheprovider", *args)


def test_a_stale_file_stops_the_run_after_every_generated_check(pytester):
    result = _run(pytester, STALE)
    result.assert_outcomes(failed=1, passed=1)
    out = result.stdout.str()
    # Both generated checks ran, so every stale file is named, not just the first.
    assert "test_stale_file FAILED" in out
    assert "test_fresh_file PASSED" in out
    assert "test_one" not in out and "test_two" not in out
    assert "the rest of the suite was not run" in out
    assert result.ret == pytest.ExitCode.TESTS_FAILED


def test_the_generated_checks_run_before_everything_else(pytester):
    result = _run(pytester, FRESH)
    result.assert_outcomes(passed=3)
    ran = [line.split(" ")[0] for line in result.outlines if line.endswith("]")]
    assert ran[0].endswith("test_fresh_file"), ran
    # The other tests keep their own order behind it.
    assert ran[1].endswith("test_one") and ran[2].endswith("test_two"), ran


def test_control_fresh_files_let_the_whole_suite_run(pytester):
    result = _run(pytester, FRESH)
    assert result.ret == pytest.ExitCode.OK
    assert "the rest of the suite was not run" not in result.stdout.str()


def test_the_switch_runs_the_rest_of_the_suite_past_a_stale_file(pytester, monkeypatch):
    monkeypatch.setenv("VFAIRNESS_RUN_PAST_STALE", "1")
    result = _run(pytester, STALE)
    result.assert_outcomes(failed=1, passed=3)
    assert "the rest of the suite was not run" not in result.stdout.str()


def test_a_failure_outside_the_generated_checks_does_not_stop_the_run(pytester):
    pytester.makeini(INI)
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(test_a_broken="def test_broken():\n    assert False\n", test_z_plain=PLAIN)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.assert_outcomes(failed=1, passed=2)


# Under pytest-xdist. Many slow plain tests, so the second worker holds a long
# queue of them while the first one runs the generated checks: without the stop
# marker that worker would run its whole queue, about an eighth of these.
SLOW_PLAIN = """
import time

import pytest

@pytest.mark.parametrize("n", range(400))
def test_plain(n):
    time.sleep(0.05)
"""


def _run_parallel(pytester, generated_source):
    pytest.importorskip("xdist")
    pytester.makeini(INI)
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(test_a_plain=SLOW_PLAIN, test_z_generated=generated_source)
    return pytester.runpytest_subprocess("-v", "-p", "no:cacheprovider", "-n", "2")


def test_a_stale_file_stops_every_xdist_worker(pytester):
    result = _run_parallel(pytester, STALE)
    out = result.stdout.str()
    # xdist prints the outcome before the test id.
    assert "FAILED test_z_generated.py::test_stale_file" in out
    assert "PASSED test_z_generated.py::test_fresh_file" in out
    assert "the rest of the suite was not run" in out
    assert result.ret != pytest.ExitCode.OK
    outcomes = result.parseoutcomes()
    assert outcomes["failed"] == 1, outcomes
    # Each worker stops after its current test once the marker is there; the
    # second worker's first share alone is 50 tests.
    plain_ran = outcomes.get("passed", 0) - 1
    assert plain_ran < 25, f"{plain_ran} plain tests ran after the stale file was found"


def test_control_fresh_files_let_every_xdist_worker_finish(pytester):
    result = _run_parallel(pytester, FRESH)
    result.assert_outcomes(passed=401)
    assert "the rest of the suite was not run" not in result.stdout.str()


@pytest.mark.parametrize(
    "module, name",
    [
        ("tests.test_kpi_spans_are_live", "test_the_published_statistics_are_not_stale"),
        (
            "tests.planted_bias.test_planted_smoke",
            "test_spec_hash_and_published_results_belong_together",
        ),
        ("tests.test_capability_status_badges", "test_the_ledger_is_not_stale"),
        ("tests.test_capability_status_badges", "test_the_pages_are_not_stale"),
        (
            "tests.test_bgl6_register_is_honest",
            "test_the_published_register_matches_the_audit_files",
        ),
        ("tests.test_beta_go_live_proof_ledger", "test_the_published_tables_match_the_ledger"),
        (
            "tests.test_search_index_is_current",
            "test_the_published_search_index_matches_the_pages",
        ),
    ],
)
def test_the_suites_generated_file_checks_carry_the_marker(module, name):
    """The seven checks the stale-file failures came from. Dropping the marker
    from one would send it back to its place in the alphabet, silently."""
    func = getattr(importlib.import_module(module), name)
    marks = [m.name for m in getattr(func, "pytestmark", [])]
    assert "generated_file" in marks, f"{module}::{name} lost its generated_file marker"
