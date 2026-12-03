"""B2c: a defect the test suite proves live is an open defect.

On 2026-11-28 the gate read 0 open while five defects that hand a reader a false
clean bill were pinned in tests (three strict xfails, two KNOWN_UNFIXED entries).
B2 reads the grading waves and B2b the second-round register, so neither could see
them. These tests hold the counter to what it claims: it finds pins, it ignores
what only looks like one, and the gate reports exactly what it finds.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import release_gate  # noqa: E402

from vfairness._coverage_limitations import COVERAGE_LIMITATIONS  # noqa: E402


def _tree(tmp_path: Path, source: str) -> Path:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_planted.py").write_text(textwrap.dedent(source), encoding="utf-8")
    return tests


def test_a_strict_xfail_is_counted(tmp_path):
    tests = _tree(
        tmp_path,
        """
        import pytest

        @pytest.mark.xfail(strict=True, reason="AUDIT FINDING")
        def test_explicitly_strict():
            assert False

        @pytest.mark.xfail(reason="strict by the project default")
        def test_strict_by_default():
            assert False
        """,
    )
    assert release_gate._pinned_open_defects(tests) == [
        "test_planted.py::test_explicitly_strict",
        "test_planted.py::test_strict_by_default",
    ]


def test_known_unfixed_entries_are_counted_and_an_empty_record_is_not(tmp_path):
    tests = _tree(
        tmp_path,
        """
        KNOWN_UNFIXED_OUT_OF_LANE = {"score_ignores_the_gate": "fix belongs in report.py"}
        KNOWN_UNFIXED: dict = {}
        """,
    )
    assert release_gate._pinned_open_defects(tests) == [
        "test_planted.py::KNOWN_UNFIXED_OUT_OF_LANE['score_ignores_the_gate']"
    ]


def test_what_only_looks_like_a_pin_is_not_counted(tmp_path):
    """OVER-COUNT CONTROL: a lenient xfail, an xfail quoted inside a string (the
    pytest plugin's own tests generate such files), and a function-local dict."""
    tests = _tree(
        tmp_path,
        '''
        import pytest

        @pytest.mark.xfail(strict=False, reason="planted")
        def test_lenient():
            pass

        GENERATED = """
        @pytest.mark.xfail(reason="known bias, tracked")
        def test_inner():
            pass
        """

        def test_local():
            KNOWN_UNFIXED = {"local": "not a record"}
            assert KNOWN_UNFIXED
        ''',
    )
    assert release_gate._pinned_open_defects(tests) == []


def test_the_gate_reports_exactly_what_the_counter_finds():
    """B2c counts the pins that are not disclosed limitations, and lists the rest on
    a line of their own. G3, the 1.0 bar, reads the same split (2026-12-01)."""
    pinned = release_gate._pinned_open_defects()
    split = release_gate._pinned_split()
    undisclosed, disclosed = split["open"], split["disclosed"]
    # Every pin lands in exactly one list: nothing is dropped on the way.
    assert len(undisclosed) + len(disclosed) == len(pinned)
    b2c = next(c for c in release_gate._beta_criteria() if c["id"] == "B2c")
    assert b2c["passes"] is (not undisclosed)
    assert b2c["measured"].startswith(f"{len(undisclosed)} pinned open"), b2c
    assert b2c["disclosed"] == disclosed
    if disclosed:
        assert f"{len(disclosed)} disclosed limitation" in b2c["measured"], b2c
    g3 = next(c for c in release_gate._criteria() if c["id"] == "G3")
    assert g3["disclosed"] == disclosed
    if undisclosed:
        assert not g3["passes"], "G3 passed while the suite pins an undisclosed live defect"


@pytest.mark.parametrize("tier", ["beta", "full"])
def test_a_pinned_defect_fails_both_tiers(monkeypatch, tier):
    """The pin must move the verdict, not only the text."""
    monkeypatch.setattr(release_gate, "_pinned_open_defects", lambda *a: ["t.py::planted"])
    if tier == "beta":
        crit = next(c for c in release_gate._beta_criteria() if c["id"] == "B2c")
    else:
        crit = next(c for c in release_gate._criteria() if c["id"] == "G3")
    assert crit["passes"] is False


# --------------------------------------------------------------------------
# DISCLOSED LIMITATIONS (2026-11-30): what lets a strict xfail out of B2c, and what
# puts it back. A planted tree with its own registry, so every check can be broken
# one at a time without touching the library.
# --------------------------------------------------------------------------

REGISTRY = {
    "unit.small_sample": {
        "coverage": {"percentile": 0.914, "basic": 0.893},
        "severity": "medium",
        "severity_rationale": "measured bounds, label overstates them, stated beside them",
    },
    "unit.other": {
        "coverage": {"percentile": 0.901},
        "severity": "low",
        "severity_rationale": "a path the library discourages",
    },
}


def _without(field: str, value: object = None) -> dict:
    """REGISTRY with ``field`` of unit.small_sample removed, or set to ``value``."""
    entry = {k: v for k, v in REGISTRY["unit.small_sample"].items() if k != field}
    if value is not None:
        entry[field] = value
    return {**REGISTRY, "unit.small_sample": entry}


PIN = """
import pytest

@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="DOCUMENTED LIMITATION: percentile 0.914, basic 0.893 at n = 30.",
)
@pytest.mark.disclosed_limitation(
    "unit.small_sample",
    warning_test="test_warns.py::test_fires",
    control_test="test_warns.py::test_silent",
)
def test_disclosed_pin():
    assert False

@pytest.mark.xfail(strict=True, reason="percentile 0.901, an undisclosed shortfall")
def test_undisclosed_pin():
    assert False
"""

WARNS = """
import pytest

def test_fires():
    key = "unit.small_sample"
    assert key

def test_silent():
    assert "unit.small_sample"
"""


def _disclosure_tree(tmp_path: Path, pin: str = PIN, warns: str | None = WARNS) -> Path:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_pins.py").write_text(textwrap.dedent(pin), encoding="utf-8")
    if warns is not None:
        (tests / "test_warns.py").write_text(textwrap.dedent(warns), encoding="utf-8")
    return tests


def test_a_disclosed_xfail_is_not_counted_and_an_undisclosed_one_is(tmp_path):
    tests = _disclosure_tree(tmp_path)
    # Both are still pins: disclosure never hides one from the counter itself.
    assert release_gate._pinned_open_defects(tests) == [
        "test_pins.py::test_disclosed_pin",
        "test_pins.py::test_undisclosed_pin",
    ]
    split = release_gate._pinned_split(tests, REGISTRY)
    assert split["open"] == ["test_pins.py::test_undisclosed_pin"]
    assert split["disclosed"] == [
        {
            "pin": "test_pins.py::test_disclosed_pin",
            "coverage": {"unit.small_sample": {"percentile": 0.914, "basic": 0.893}},
            "severity": {"unit.small_sample": "medium"},
        }
    ]
    assert release_gate._disclosed_text(split["disclosed"]) == (
        "1 disclosed limitation, coverage measured and stated against a nominal 0.95, "
        "each with its assessed severity: unit.small_sample 0.893 to 0.914 (medium)"
    )


@pytest.mark.parametrize(
    "pin,warns,registry,why",
    [
        # The warning test is removed.
        (PIN, WARNS.replace("def test_fires", "def test_renamed"), REGISTRY, "does not exist"),
        (PIN, None, REGISTRY, "cannot be read"),
        # The control test is removed.
        (PIN, WARNS.replace("def test_silent", "def test_gone"), REGISTRY, "does not exist"),
        # A linked test no suite is sure to run.
        (
            PIN,
            WARNS.replace("def test_fires", "@pytest.mark.xfail(reason='x')\ndef test_fires"),
            REGISTRY,
            "is marked xfail",
        ),
        (
            PIN,
            WARNS.replace("def test_silent", "@pytest.mark.slow\ndef test_silent"),
            REGISTRY,
            "is marked slow",
        ),
        (
            PIN,
            WARNS.replace("import pytest", "import pytest\npytestmark = pytest.mark.skip"),
            REGISTRY,
            "is marked skip",
        ),
        # The linked test is about something else.
        (PIN, WARNS.replace('key = "unit.small_sample"', 'key = "x"'), REGISTRY, "does not name"),
        # The number the user is told is not the number the pin measured.
        (
            PIN,
            WARNS,
            {
                **REGISTRY,
                "unit.small_sample": {
                    **REGISTRY["unit.small_sample"],
                    "coverage": {"percentile": 0.914, "basic": 0.889},
                },
            },
            "basic coverage 0.889, which is not in the xfail reason",
        ),
        (PIN.replace("basic 0.893", "basic 0.90"), WARNS, REGISTRY, "not in the xfail reason"),
        # A prefix is not the figure: 0.91 is not 0.914.
        (PIN.replace("0.914", "0.9140"), WARNS, REGISTRY, "not in the xfail reason"),
        # The registry does not hold the limitation, or cannot be read at all.
        (PIN, WARNS, {"unit.other": REGISTRY["unit.other"]}, "not in the coverage registry"),
        (PIN, WARNS, None, "could not be imported"),
        (PIN, WARNS, _without("coverage", {}), "states no measured coverage"),
        # A limitation nobody ranked (2026-12-01): no severity, one off the census
        # scale, or a severity with no reason given for it.
        (PIN, WARNS, _without("severity"), "carries no assessed severity"),
        (PIN, WARNS, _without("severity", "minor"), "carries no assessed severity"),
        (PIN, WARNS, _without("severity", "Medium"), "carries no assessed severity"),
        (PIN, WARNS, _without("severity_rationale"), "states no reason for its severity"),
        (PIN, WARNS, _without("severity_rationale", "  "), "states no reason for its severity"),
        # A link that is not a literal.
        (PIN.replace('"unit.small_sample",', "KEY,"), WARNS, REGISTRY, "as literals"),
        (
            PIN.replace('warning_test="test_warns.py::test_fires"', "warning_test=WARN"),
            WARNS,
            REGISTRY,
            "warning_test is not a literal",
        ),
    ],
)
def test_a_disclosure_whose_evidence_is_gone_is_counted_again(tmp_path, pin, warns, registry, why):
    tests = _disclosure_tree(tmp_path, pin, warns)
    split = release_gate._pinned_split(tests, registry)
    assert split["disclosed"] == []
    assert split["open"][0].startswith("test_pins.py::test_disclosed_pin (disclosure refused: ")
    assert why in split["open"][0], split["open"][0]
    assert split["open"][1] == "test_pins.py::test_undisclosed_pin"


def test_a_lenient_xfail_cannot_be_disclosed_into_silence(tmp_path):
    """A disclosure is only for a STRICT xfail, the one that goes red the day the
    shortfall is fixed. A lenient one is not a pin at all (it never was), so the
    marker on it changes nothing in either list."""
    tests = _disclosure_tree(tmp_path, PIN.replace("strict=True", "strict=False", 1))
    split = release_gate._pinned_split(tests, REGISTRY)
    assert split == {"open": ["test_pins.py::test_undisclosed_pin"], "disclosed": []}


def test_the_three_coverage_pins_are_the_disclosed_ones_and_their_figures_match():
    """The live tree: exactly the three coverage shortfalls are disclosed, each still
    a strict xfail, and every figure the library states sits in its pin's reason,
    recomputed here from the xfail reasons pytest itself reads."""
    from tests import test_statistical_validity_coverage as c1
    from tests import test_statistical_validity_coverage_2 as c2

    split = release_gate._pinned_split()
    assert {d["pin"] for d in split["disclosed"]} == {
        "test_statistical_validity_coverage.py::test_bootstrap_ci_small_skewed_samples_fall_short",
        "test_statistical_validity_coverage.py::"
        "test_stratified_bootstrap_ci_rare_events_in_a_small_stratum_fall_short",
        "test_statistical_validity_coverage_2.py::"
        "test_nondeterminism_bootstrap_ci_of_a_heavy_tailed_spread_falls_short",
    }
    fns = {
        "test_bootstrap_ci_small_skewed_samples_fall_short": c1,
        "test_stratified_bootstrap_ci_rare_events_in_a_small_stratum_fall_short": c1,
        "test_nondeterminism_bootstrap_ci_of_a_heavy_tailed_spread_falls_short": c2,
    }
    stated = set()
    for name, module in fns.items():
        marks = {m.name: m for m in getattr(module, name).pytestmark}
        assert marks["xfail"].kwargs["strict"] is True
        reason = marks["xfail"].kwargs["reason"]
        for key in marks["disclosed_limitation"].args:
            stated.add(key)
            for figure in COVERAGE_LIMITATIONS[key]["coverage"].values():
                assert f"{figure:.3f}" in reason, (name, key, figure)
    assert stated == set(COVERAGE_LIMITATIONS)


def test_b2c_lists_disclosed_limitations_and_passes_only_without_open_ones(monkeypatch):
    disclosed = [
        {
            "pin": "t.py::shortfall",
            "coverage": {"k": {"percentile": 0.914}},
            "severity": {"k": "medium"},
        }
    ]
    monkeypatch.setattr(
        release_gate, "_pinned_split", lambda *a, **k: {"open": [], "disclosed": disclosed}
    )
    b2c = next(c for c in release_gate._beta_criteria() if c["id"] == "B2c")
    assert b2c["passes"] is True
    assert b2c["measured"] == (
        "0 pinned open; 1 disclosed limitation, coverage measured and stated against a "
        "nominal 0.95, each with its assessed severity: k 0.914 (medium)"
    )
    monkeypatch.setattr(
        release_gate,
        "_pinned_split",
        lambda *a, **k: {"open": ["t.py::planted"], "disclosed": disclosed},
    )
    b2c = next(c for c in release_gate._beta_criteria() if c["id"] == "B2c")
    assert b2c["passes"] is False and b2c["measured"].startswith("1 pinned open: t.py::planted")


# --------------------------------------------------------------------------
# THE 1.0 BAR READS THE SAME DISCLOSURE TEST (the maintainer's decision of
# 2026-12-01, "1.0 too"). G3 counts a pin unless _pinned_split, the function B2c
# reads, accepts it as disclosed, which since that day needs an assessed severity;
# G4 counts every counted open defect as unassessed. The graded register is held at
# zero open here, so what moves G3 and G4 is the pins and nothing else, and the
# surface walk is read once per module because it is the slow part of _criteria.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _kpis():
    lk = release_gate.library_kpis
    grading = dict(lk.grading())
    grading["by_grade"] = {
        k: v for k, v in (grading.get("by_grade") or {}).items() if k != "DEFECT OPEN"
    }
    return {
        "_walk_public_surface": lk._walk_public_surface(),
        "grading": grading,
        "_package": lk._package(),
        "graded_items": lk.graded_items(),
        "defects": lk.defects(),
    }


@pytest.fixture
def full_gate(monkeypatch, _kpis):
    """``full_gate(tests_dir, registry)`` -> the full gate's criteria by id, its pins
    read from ``tests_dir`` with ``registry`` through the real _pinned_split."""
    for name, value in _kpis.items():
        monkeypatch.setattr(release_gate.library_kpis, name, lambda v=value: v)
    split = release_gate._pinned_split

    def run(tests_dir=None, registry=True):
        monkeypatch.setattr(
            release_gate, "_pinned_split", lambda *a, **k: split(tests_dir, registry)
        )
        return {c["id"]: c for c in release_gate._criteria()}

    return run


def test_g3_and_g4_do_not_count_a_disclosed_limitation_and_still_count_an_undisclosed_pin(
    tmp_path, full_gate
):
    tests = _disclosure_tree(tmp_path)
    # Recomputed from the planted source, not read from the gate: two strict xfails,
    # one of them disclosed with a severity, the other a bare pin.
    assert len(release_gate._pinned_open_defects(tests)) == 2
    by_id = full_gate(tests, REGISTRY)
    assert by_id["G3"]["measured"].startswith("1 open; 1 disclosed limitation"), by_id["G3"]
    assert "unit.small_sample 0.893 to 0.914 (medium)" in by_id["G3"]["measured"]
    assert [d["pin"] for d in by_id["G3"]["disclosed"]] == ["test_pins.py::test_disclosed_pin"]
    assert by_id["G3"]["passes"] is False
    assert by_id["G4"]["measured"] == (
        "1 unassessed; the 1 disclosed pin carries one for each limitation named: "
        "unit.small_sample medium"
    )
    assert by_id["G4"]["passes"] is False


def test_g3_and_g4_pass_when_the_only_pin_is_disclosed_with_a_severity(tmp_path, full_gate):
    """HEALTHY CONTROL: a disclosed limitation alone leaves both criteria passing, so
    the rule does not simply fail every pin."""
    pin = PIN.split('@pytest.mark.xfail(strict=True, reason="percentile 0.901')[0]
    tests = _disclosure_tree(tmp_path, pin)
    assert release_gate._pinned_open_defects(tests) == ["test_pins.py::test_disclosed_pin"]
    by_id = full_gate(tests, REGISTRY)
    assert by_id["G3"]["passes"] is True and by_id["G3"]["measured"].startswith("0 open; ")
    assert by_id["G4"]["passes"] is True and by_id["G4"]["measured"].startswith("0 unassessed; ")


@pytest.mark.parametrize(
    "registry",
    [_without("severity"), _without("severity", "negligible"), _without("severity_rationale")],
    ids=["no severity", "off the scale", "no rationale"],
)
def test_a_limitation_whose_severity_is_removed_is_open_in_g3_and_unassessed_in_g4(
    tmp_path, full_gate, registry
):
    tests = _disclosure_tree(tmp_path)
    by_id = full_gate(tests, registry)
    assert by_id["G3"]["measured"] == "2 open", by_id["G3"]
    assert by_id["G3"]["disclosed"] == [] and by_id["G3"]["passes"] is False
    assert by_id["G4"]["measured"] == "2 unassessed", by_id["G4"]
    assert by_id["G4"]["passes"] is False
    # B2c reads the same split, so the beta bar refuses it too.
    split = release_gate._pinned_split(tests, registry)
    assert len(split["open"]) == 2 and split["disclosed"] == []


def test_a_refused_disclosure_with_a_severity_still_counts_in_g3_and_g4(tmp_path, full_gate):
    """The severity was assessed for the disclosed state. With the warning test gone
    that state no longer holds, so the pin is open AND unassessed, whatever rung the
    registry still names."""
    tests = _disclosure_tree(tmp_path, warns=WARNS.replace("def test_fires", "def test_gone"))
    by_id = full_gate(tests, REGISTRY)
    assert by_id["G3"]["measured"] == "2 open" and by_id["G4"]["measured"] == "2 unassessed"


def test_the_live_tree_passes_g3_and_g4_with_the_three_coverage_limitations_disclosed(full_gate):
    """The library's own pins and registry, through the real gate: the three coverage
    pins are disclosed, each limitation they name carries its severity, nothing else
    is pinned, so G3 and G4 pass. The graded register is held at zero open by the
    fixture: this is about the pins, not about today's audit waves."""
    by_id = full_gate()
    assert by_id["G3"]["passes"] is True, by_id["G3"]["measured"]
    assert by_id["G4"]["passes"] is True, by_id["G4"]["measured"]
    assert len(by_id["G3"]["disclosed"]) == 3
    assert by_id["G3"]["measured"].startswith("0 open; 3 disclosed limitations")
    assert by_id["G4"]["measured"].startswith("0 unassessed; the 3 disclosed pins carry one")
    named = {k: s for d in by_id["G3"]["disclosed"] for k, s in d["severity"].items()}
    assert named == {k: e["severity"] for k, e in COVERAGE_LIMITATIONS.items()}
    for key, severity in named.items():
        assert f"{key} {severity}" in by_id["G4"]["measured"]


def test_the_live_tree_counts_a_limitation_again_once_its_severity_is_removed(
    monkeypatch, full_gate
):
    from vfairness import _coverage_limitations as cl

    key = "stratified_bootstrap_ci.rare_outcome_small_stratum"
    monkeypatch.delitem(cl.COVERAGE_LIMITATIONS[key], "severity")
    by_id = full_gate()
    assert by_id["G3"]["measured"].startswith("1 open; 2 disclosed limitations"), by_id["G3"]
    assert by_id["G3"]["passes"] is False and len(by_id["G3"]["disclosed"]) == 2
    assert key not in by_id["G3"]["measured"]
    assert by_id["G4"]["measured"].startswith("1 unassessed; ") and not by_id["G4"]["passes"]


@pytest.mark.parametrize("key", sorted(COVERAGE_LIMITATIONS))
def test_every_registered_limitation_carries_a_severity_and_a_reason(key):
    entry = COVERAGE_LIMITATIONS[key]
    assert entry.get("severity") in release_gate.SEVERITY_SCALE, entry.get("severity")
    assert isinstance(entry.get("severity_rationale"), str) and entry["severity_rationale"].strip()
