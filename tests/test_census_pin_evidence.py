"""Later pin and sabotage evidence may raise the ledger only by what it proves.

Stage 4 of docs/BETA_GO_LIVE_PLAN.md asks for every BGL-A pin to be shown going red
with its defect put back. That evidence, and pins written for BGL-B capabilities,
arrive as dated files ``docs/census-pins-<date>-<batch>.json`` beside the census,
which is never edited after its date. scripts/beta_go_live_ledger.py reads them.

The defect to prevent is the one this ledger exists for, turned on its own input: a
row that SAYS a pin went red becoming ``sabotage_verified`` without anything in the
tree to back it. So every refusal is proved here on a planted file in a throwaway
tree, beside a control that proves sound evidence is still credited (refusing
everything would pass every refusal test and is the reverse defect).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ledger():
    return _load("_bgl_ledger_under_test", "scripts/beta_go_live_ledger.py")


#: A registry of four, one per rung, so every rung is exercised at once.
REGISTRY = {"cap_a": {}, "cap_b": {}, "cap_c": {}, "cap_d": {}}

NEW_TESTS = """
def test_refuses():
    assert True


def helper_not_a_test():
    pass


def test_outer():
    def test_nested():
        pass


class TestThing:
    def test_method(self):
        pass


class Helper:
    def test_in_a_non_test_class(self):
        pass
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A minimal package root: census, header, and two test files."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "vfairness").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "_beta_go_live_header.py", tmp_path / "scripts")
    (tmp_path / "tests" / "test_old.py").write_text("def test_old():\n    pass\n")
    (tmp_path / "tests" / "test_new.py").write_text(NEW_TESTS)
    census = {
        "measured_on": "2026-09-11",
        "commit": "0000000",
        "stage1": {"date": "2026-09-17"},
        "capabilities": {
            "cap_a": _row(pins=["tests/test_old.py"]),
            "cap_b": _row(),
            "cap_c": _row(reached=False, judged=0),
            "cap_d": _row(open_defects=1, severities=["high"], fix_minutes=30),
        },
    }
    (tmp_path / "docs" / "beta-go-live-census-2026-09-11.json").write_text(json.dumps(census))
    return tmp_path


def _row(**over) -> dict:
    base = {
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [],
        "fix_minutes": 0,
        "shared_with": [],
    }
    base.update(over)
    return base


def _plant(root: Path, batch: str, caps: dict, measured_on: str = "2026-11-28") -> Path:
    path = root / "docs" / f"census-pins-{measured_on}-{batch}.json"
    path.write_text(
        json.dumps(
            {
                "_what_this_is": "planted by a test",
                "measured_on": measured_on,
                "batch": batch,
                "capabilities": caps,
            }
        )
    )
    return path


SABOTAGE = "reverted the guard in src/x.py; pytest tests/test_new.py::test_refuses; 1 failed"
GOOD_PIN = "tests/test_new.py::test_refuses"


def _records(ledger, root):
    return ledger.compute_records(root, REGISTRY)


# ---------------------------------------------------------------------------
# Controls: sound evidence is credited, and no evidence changes nothing.
# ---------------------------------------------------------------------------


def test_with_no_later_file_the_census_alone_decides(ledger, tree) -> None:
    records, refusals, as_of = _records(ledger, tree)
    assert refusals == []
    assert {k: r["batch"] for k, r in records.items()} == {
        "cap_a": "BGL-A",
        "cap_b": "BGL-B",
        "cap_c": "BGL-C",
        "cap_d": "BGL-D",
    }
    assert not any(r["sabotage_verified"] for r in records.values())
    assert all(r["pin_tests"] == [] for r in records.values())
    assert as_of == "2026-09-17"


def test_a_sabotage_of_an_existing_bgl_a_pin_is_verified(ledger, tree) -> None:
    _plant(tree, "S-1", {"cap_a": {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    records, refusals, as_of = _records(ledger, tree)
    assert refusals == []
    assert records["cap_a"]["batch"] == "BGL-A"
    assert records["cap_a"]["sabotage_verified"] is True
    assert records["cap_a"]["pin_tests"] == [GOOD_PIN]
    # census order kept, the new file appended
    assert records["cap_a"]["pins"] == ["tests/test_old.py", "tests/test_new.py"]
    assert as_of == "2026-11-28"


def test_a_class_method_pin_with_a_parameter_id_counts(ledger, tree) -> None:
    pin = "tests/test_new.py::TestThing::test_method[case-1]"
    _plant(tree, "S-1", {"cap_a": {"pins": [pin], "sabotage": SABOTAGE, "restored": True}})
    records, refusals, _ = _records(ledger, tree)
    assert refusals == []
    assert records["cap_a"]["sabotage_verified"] is True


# ---------------------------------------------------------------------------
# The ladder: a later pin can lift B to A, and can never lift a defect.
# ---------------------------------------------------------------------------


def test_a_later_pin_upgrades_bgl_b_to_bgl_a(ledger, tree) -> None:
    _plant(tree, "P3-A1", {"cap_b": {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    records, refusals, _ = _records(ledger, tree)
    assert refusals == []
    assert records["cap_b"]["batch"] == "BGL-A"
    assert records["cap_b"]["pins"] == ["tests/test_new.py"]
    assert records["cap_b"]["sabotage_verified"] is True


def test_a_pin_without_a_sabotage_upgrades_but_is_not_verified(ledger, tree) -> None:
    _plant(tree, "P3-A1", {"cap_b": {"pins": [GOOD_PIN]}})
    records, refusals, _ = _records(ledger, tree)
    assert refusals == []
    assert records["cap_b"]["batch"] == "BGL-A"
    assert records["cap_b"]["sabotage_verified"] is False


@pytest.mark.parametrize("cap, rung", [("cap_d", "BGL-D"), ("cap_c", "BGL-C")])
def test_a_later_pin_never_lifts_a_defect_or_an_unreached_capability(
    ledger, tree, cap, rung
) -> None:
    _plant(tree, "P3-A1", {cap: {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    records, refusals, _ = _records(ledger, tree)
    assert refusals == []
    assert records[cap]["batch"] == rung
    assert records[cap]["sabotage_verified"] is False
    if cap == "cap_d":
        assert records[cap]["open_defects"] == 1


# ---------------------------------------------------------------------------
# Refusals. Each drops the row whole and fails the run.
# ---------------------------------------------------------------------------


def test_a_row_for_an_unregistered_capability_is_refused(ledger, tree) -> None:
    _plant(tree, "S-1", {"not_a_cap": {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    records, refusals, as_of = _records(ledger, tree)
    assert any("not_a_cap" in r and "not a registered capability" in r for r in refusals)
    assert "not_a_cap" not in records
    assert as_of == "2026-09-17", "a refused file must not move the counts' date"


@pytest.mark.parametrize(
    "pin",
    [
        "tests/test_new.py::test_gone",  # the test was renamed or deleted
        "tests/test_missing.py::test_refuses",  # the file is gone
        "tests/test_new.py",  # a file, not a test
        "tests/test_new.py::helper_not_a_test",  # never collected by pytest
        "tests/test_new.py::test_nested",  # not at module level
        "tests/test_new.py::Helper::test_in_a_non_test_class",
        "../tests/test_new.py::test_refuses",
        "src/vfairness/x.py::test_refuses",
    ],
)
def test_a_sabotage_whose_pin_does_not_survive_is_refused_and_not_verified(
    ledger, tree, pin
) -> None:
    _plant(tree, "S-1", {"cap_b": {"pins": [pin], "sabotage": SABOTAGE, "restored": True}})
    records, refusals, _ = _records(ledger, tree)
    assert any("cap_b" in r and "none of its pins" in r for r in refusals), refusals
    assert records["cap_b"]["batch"] == "BGL-B"
    assert records["cap_b"]["sabotage_verified"] is False
    assert records["cap_b"]["pin_tests"] == []


def test_a_pin_that_vanishes_later_takes_the_verification_with_it(ledger, tree) -> None:
    _plant(tree, "S-1", {"cap_a": {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    assert _records(ledger, tree)[0]["cap_a"]["sabotage_verified"] is True
    (tree / "tests" / "test_new.py").write_text("def test_renamed():\n    pass\n")
    records, refusals, _ = _records(ledger, tree)
    assert records["cap_a"]["sabotage_verified"] is False
    assert records["cap_a"]["batch"] == "BGL-A", "the census pin still stands"
    assert refusals


@pytest.mark.parametrize("restored", [False, None])
def test_a_sabotage_not_recorded_as_restored_is_refused(ledger, tree, restored) -> None:
    row = {"pins": [GOOD_PIN], "sabotage": SABOTAGE}
    if restored is not None:
        row["restored"] = restored
    _plant(tree, "S-1", {"cap_b": row})
    records, refusals, _ = _records(ledger, tree)
    assert any("restored" in r for r in refusals)
    assert records["cap_b"]["sabotage_verified"] is False
    assert records["cap_b"]["batch"] == "BGL-B"


def test_two_files_disagreeing_about_a_sabotage_are_refused(ledger, tree) -> None:
    _plant(tree, "S-1", {"cap_a": {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    _plant(tree, "S-2", {"cap_a": {"pins": [GOOD_PIN], "sabotage": "", "restored": True}})
    records, refusals, _ = _records(ledger, tree)
    assert any("cap_a" in r and "disagree" in r for r in refusals), refusals
    assert records["cap_a"]["sabotage_verified"] is False


def test_two_files_that_agree_are_not_a_disagreement(ledger, tree) -> None:
    """Control for the test above: two red sabotages of one capability's pins are
    more evidence, not a conflict, and a pins-only row states nothing."""
    other = "tests/test_new.py::TestThing::test_method"
    _plant(tree, "S-1", {"cap_a": {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    _plant(tree, "S-2", {"cap_a": {"pins": [other], "sabotage": "other red run", "restored": True}})
    _plant(tree, "P3-A1", {"cap_a": {"pins": [GOOD_PIN]}})
    records, refusals, _ = _records(ledger, tree)
    assert refusals == []
    assert records["cap_a"]["sabotage_verified"] is True
    assert records["cap_a"]["pin_tests"] == sorted([GOOD_PIN, other])


@pytest.mark.parametrize(
    "text, why",
    [
        ('{"measured_on": "2026-11-28", "capabilities": {"cap_b": {}, "cap_b": {}}}', "duplicate"),
        ('{"measured_on": "2026-11-28"}', "capabilities"),
        ('{"measured_on": "28.11.2026", "capabilities": {}}', "measured_on"),
        ("{not json", "JSON"),
    ],
)
def test_a_malformed_file_is_refused(ledger, tree, text, why) -> None:
    (tree / "docs" / "census-pins-2026-11-28-X.json").write_text(text)
    _records_, refusals, _ = _records(ledger, tree)
    assert any(why in r for r in refusals), refusals


@pytest.mark.parametrize(
    "row",
    [
        {"pins": GOOD_PIN},
        {"pins": [GOOD_PIN], "sabotage": True, "restored": True},
        {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": "yes"},
        [GOOD_PIN],
    ],
)
def test_a_malformed_row_is_refused(ledger, tree, row) -> None:
    _plant(tree, "S-1", {"cap_b": row})
    records, refusals, _ = _records(ledger, tree)
    assert refusals
    assert records["cap_b"]["batch"] == "BGL-B"


# ---------------------------------------------------------------------------
# The run: a refusal fails --check even when the ledger text is current.
# ---------------------------------------------------------------------------


def test_a_refusal_fails_check_and_blocks_the_write(ledger, tree, capsys) -> None:
    assert ledger.main([], root=tree, registry=REGISTRY) == 0
    out = tree / "src" / "vfairness" / "_proof_status.py"
    written = out.read_text(encoding="utf-8")
    assert ledger.main(["--check"], root=tree, registry=REGISTRY) == 0
    capsys.readouterr()

    _plant(tree, "S-1", {"not_a_cap": {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    assert ledger.main(["--check"], root=tree, registry=REGISTRY) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert ledger.main([], root=tree, registry=REGISTRY) == 1
    assert out.read_text(encoding="utf-8") == written, "a refused run rewrote the ledger"


def test_the_written_ledger_carries_the_new_fields(ledger, tree) -> None:
    _plant(tree, "S-1", {"cap_b": {"pins": [GOOD_PIN], "sabotage": SABOTAGE, "restored": True}})
    assert ledger.main([], root=tree, registry=REGISTRY) == 0
    ns: dict = {}
    exec((tree / "src" / "vfairness" / "_proof_status.py").read_text(encoding="utf-8"), ns)
    assert ns["CAPABILITY_PROOF"]["cap_b"]["sabotage_verified"] is True
    assert ns["CAPABILITY_PROOF"]["cap_a"]["sabotage_verified"] is False
    assert ns["sabotage_summary"]() == {
        "BGL-A": 2,
        "sabotage_verified": 1,
        "not_sabotage_verified": 1,
    }
    # proof_summary stays one count per batch, summing to the capabilities
    assert sum(ns["proof_summary"]().values()) == len(REGISTRY)


# ---------------------------------------------------------------------------
# The committed ledger and its consumers.
# ---------------------------------------------------------------------------


def test_the_committed_ledger_never_verifies_outside_bgl_a() -> None:
    from vfairness._proof_status import CAPABILITY_PROOF, sabotage_summary

    ledger_mod = _load("_bgl_ledger_committed", "scripts/beta_go_live_ledger.py")
    for key, rec in CAPABILITY_PROOF.items():
        assert isinstance(rec["sabotage_verified"], bool), key
        if rec["sabotage_verified"]:
            assert rec["batch"] == "BGL-A", f"{key} is verified while {rec['batch']}"
            assert rec["pin_tests"], f"{key} is verified with no pin test"
        for t in rec["pin_tests"]:
            assert ledger_mod.pin_test_exists(ROOT, t), f"{key} names a pin that is gone: {t}"
    s = sabotage_summary()
    assert s["BGL-A"] == sum(1 for r in CAPABILITY_PROOF.values() if r["batch"] == "BGL-A")
    assert s["sabotage_verified"] + s["not_sabotage_verified"] == s["BGL-A"]


def test_the_stage4_line_counts_only_true(monkeypatch) -> None:
    docs = _load("_bgl_docs_under_test", "scripts/beta_go_live_docs.py")
    proof = {
        "a1": {"batch": "BGL-A", "sabotage_verified": True},
        "a2": {"batch": "BGL-A", "sabotage_verified": "yes"},
        "a3": {"batch": "BGL-A"},  # an older ledger that never measured it
        "b1": {"batch": "BGL-B", "sabotage_verified": True},
    }
    monkeypatch.setattr(docs, "_load", lambda: (proof, {}, {}, "", ""))
    monkeypatch.setattr(docs, "_counts_as_of", lambda: "2026-11-28")
    text = docs.stage4_block()
    assert "1 of 3 BGL-A capabilities are sabotage-verified" in text
    assert "The other 2" in text
    monkeypatch.setattr(docs, "_load", lambda: ({"b1": {"batch": "BGL-B"}}, {}, {}, "", ""))
    assert "not a pass" in docs.stage4_block()


def test_the_manifest_counts_stage4_inside_bgl_a_only() -> None:
    from vfairness._manifest import _proof_counts

    proof = {
        "a1": {"batch": "BGL-A", "sabotage_verified": True, "open_defects": 0, "fix_minutes": 0},
        "a2": {"batch": "BGL-A", "sabotage_verified": False, "open_defects": 0, "fix_minutes": 0},
        "a3": {"batch": "BGL-A", "open_defects": 0, "fix_minutes": 0},
        "d1": {"batch": "BGL-D", "sabotage_verified": True, "open_defects": 1, "fix_minutes": 9},
    }
    counts = _proof_counts(proof)
    assert counts["sabotage_verified"] == 1
    assert counts["BGL-A"] == 3


def test_the_stamp_asserts_a_sabotage_the_ledger_records() -> None:
    stamp = _load("_stamp_under_test_census_pins", "scripts/stamp_proof_status.py")
    assert stamp._sabotaged({"sabotaged": False}, {"sabotage_verified": True}) is True
    assert stamp._sabotaged({"sabotaged": True}, {}) is True
    assert stamp._sabotaged({"sabotaged": False}, {"sabotage_verified": False}) is False
    assert stamp._sabotaged({"sabotaged": False}, {"sabotage_verified": "yes"}) is False
    assert stamp._sabotaged({}, {}) is False
