#!/usr/bin/env python3
"""Regenerate ``src/vfairness/_proof_status.py`` from the Beta Go-Live evidence files.

The evidence file (``docs/beta-go-live-census-2026-09-11.json``) is the
record of what was actually EXECUTED against each capability. This script turns
it into the committed ledger, and it FAILS CLOSED at every step:

* a capability with no evidence entry becomes BGL-C UNPROVEN, never BGL-A;
* a BGL-A claim whose pin file does not exist on disk is refused outright;
* a capability present in the registry but absent from the evidence is reported,
  not skipped.

LATER PIN EVIDENCE. The census file is dated and is never edited after the fact.
Pins written later, and sabotage checks of pins, are recorded in NEW files, one per
batch, named ``docs/census-pins-<date>-<batch>.json``::

    {"_what_this_is": "...", "measured_on": "2026-11-28", "batch": "P3-A1",
     "capabilities": {"<dispatch_key>": {
        "pins": ["tests/test_x.py::test_name"],
        "sabotage": "<what was reverted in which file, the command, the red output>",
        "restored": true}}}

A row's pins are added to the census pins of that capability, and so can lift it
from BGL-B to BGL-A through ``assign_batch``; nothing here can lift a defect. A
later pin counts only if its test file exists and the named test function is
defined in it (read with ``ast``). ``sabotage`` is a claim with three states:
absent or null says nothing, an empty string says the pin was NOT shown to fail,
and a non-empty string says it went red. A capability is ``sabotage_verified``
only when a row records a non-empty sabotage, ``restored`` is true, at least one
of that row's pins survives the existence check, and the capability is BGL-A.

Refused, loudly, with the whole row dropped and a non-zero exit: a row for a
capability that is not registered, a sabotage with no surviving pin, a sabotage
whose ``restored`` is not true, two files disagreeing about one capability's
sabotage, and a file or row that is malformed. A refusal never turns into credit,
and the ledger is not written while any evidence is refused.

Usage:
    python scripts/beta_go_live_ledger.py            # rewrite the ledger
    python scripts/beta_go_live_ledger.py --check    # exit 1 if it is stale or refused
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "docs" / "beta-go-live-census-2026-09-11.json"
LEDGER = ROOT / "src" / "vfairness" / "_proof_status.py"
HEADER = ROOT / "scripts" / "_beta_go_live_header.py"
PINS_GLOB = "census-pins-*.json"

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def assign_batch(rec: dict, pins: list[str]) -> str:
    """The ladder, in one place. Order matters: a defect outranks every pin."""
    if rec.get("open_defects", 0) >= 1:
        return "BGL-D"
    if not rec.get("judged", 0):
        return "BGL-C"
    if not rec.get("reached", False):
        return "BGL-C"
    return "BGL-A" if pins else "BGL-B"


def _no_duplicate_keys(pairs: list) -> dict:
    """json.loads keeps the LAST of two equal keys and says nothing. In an evidence
    file that is a row silently replaced by its twin, so it is refused instead."""
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def pin_test_exists(root: Path, nodeid: str) -> bool:
    """True if ``nodeid`` names a test function that is really defined in the tree.

    A file that exists is not enough for a later pin: the sabotage evidence is about
    ONE test, and a renamed or deleted test leaves the file standing while the claim
    points at nothing. Read with ``ast`` rather than imported, so nothing in the test
    module runs. Accepted shapes: ``tests/x.py::test_f``, ``tests/x.py::TestC::test_m``,
    either with a ``[param]`` suffix. Anything else does not count.
    """
    if not isinstance(nodeid, str) or "::" not in nodeid:
        return False
    file_part, *names = nodeid.split("::")
    rel = Path(file_part)
    if (
        not names
        or not all(names)
        or rel.is_absolute()
        or ".." in rel.parts
        or rel.parts[:1] != ("tests",)
        or rel.suffix != ".py"
    ):
        return False
    path = root / rel
    if not path.is_file():
        return False
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return False
    names[-1] = names[-1].split("[", 1)[0]
    body = tree.body
    for i, name in enumerate(names):
        last = i == len(names) - 1
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef) if last else (ast.ClassDef,)
        node = next((n for n in body if isinstance(n, kinds) and n.name == name), None)
        if node is None:
            return False
        if last:
            # pytest collects test* functions inside Test* classes; anything else
            # named here would never run, so it cannot hold a refusal.
            return name.startswith("test")
        if not name.startswith("Test"):
            return False
        body = node.body
    return False


def collect_later_pins(root: Path, registry) -> tuple[dict[str, dict], list[str], list[str]]:
    """Read every ``docs/census-pins-*.json`` under ``root``.

    Returns ``(by_capability, refusals, dates)``. ``by_capability`` maps a dispatch
    key to ``{"pin_tests": [...], "sabotage_verified": bool}`` built only from rows
    that were accepted; ``dates`` are the ``measured_on`` of files that contributed.
    """
    refusals: list[str] = []
    rows: dict[str, list[tuple[str, bool | None, list[str], str]]] = {}
    for path in sorted((root / "docs").glob(PINS_GLOB)):
        label = f"docs/{path.name}"
        try:
            data = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys
            )
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            refusals.append(f"{label}: not readable JSON ({exc})")
            continue
        if not isinstance(data, dict) or not isinstance(data.get("capabilities"), dict):
            refusals.append(f"{label}: no 'capabilities' object")
            continue
        measured_on = data.get("measured_on")
        if not isinstance(measured_on, str) or not _DATE.match(measured_on):
            refusals.append(f"{label}: 'measured_on' is not a YYYY-MM-DD date ({measured_on!r})")
            continue
        for key, row in sorted(data["capabilities"].items()):
            where = f"{label} [{key}]"
            if key not in registry:
                refusals.append(f"{where}: not a registered capability")
                continue
            if not isinstance(row, dict):
                refusals.append(f"{where}: the row is not an object")
                continue
            pins = row.get("pins", [])
            sabotage = row.get("sabotage")
            restored = row.get("restored")
            if not isinstance(pins, list) or not all(isinstance(p, str) for p in pins):
                refusals.append(f"{where}: 'pins' is not a list of strings")
                continue
            if sabotage is not None and not isinstance(sabotage, str):
                refusals.append(f"{where}: 'sabotage' is not a string")
                continue
            if restored is not None and not isinstance(restored, bool):
                refusals.append(f"{where}: 'restored' is not true or false")
                continue
            surviving = sorted({p for p in pins if pin_test_exists(root, p)})
            dropped = sorted(set(pins) - set(surviving))
            if dropped:
                print(
                    f"  refusing pin(s) that are not a test function in the tree for {where}: "
                    f"{dropped}",
                    file=sys.stderr,
                )
            claim = None if sabotage is None else bool(sabotage.strip())
            if claim and restored is not True:
                refusals.append(
                    f"{where}: records a sabotage but 'restored' is {restored!r}, so the "
                    "tree it was measured on may still carry the defect"
                )
                continue
            if claim and not surviving:
                refusals.append(
                    f"{where}: records a sabotage but none of its pins {pins} is a test "
                    "function in the tree, so the sabotage is about nothing that exists"
                )
                continue
            rows.setdefault(key, []).append((label, claim, surviving, measured_on))

    out: dict[str, dict] = {}
    dates: set[str] = set()
    for key, found in sorted(rows.items()):
        said = {c for _l, c, _p, _d in found if c is not None}
        if len(said) > 1:
            yes = sorted(lbl for lbl, c, _p, _d in found if c is True)
            no = sorted(lbl for lbl, c, _p, _d in found if c is False)
            refusals.append(
                f"{key}: evidence files disagree about its sabotage (went red in {yes}, "
                f"recorded as not shown to fail in {no})"
            )
            found = [r for r in found if r[1] is None]
        if not found:
            continue
        out[key] = {
            "pin_tests": sorted({p for _l, _c, ps, _d in found for p in ps}),
            "sabotage_verified": any(c is True and ps for _l, c, ps, _d in found),
        }
        dates.update(d for _l, _c, _p, d in found)
    return out, refusals, sorted(dates)


def compute_records(root: Path, registry) -> tuple[dict, list[str], str]:
    """Per-capability records, the refusals, and the date the counts are true for."""
    evidence = json.loads((root / EVIDENCE.relative_to(ROOT)).read_text(encoding="utf-8"))
    per_cap = evidence["capabilities"]
    later, refusals, later_dates = collect_later_pins(root, registry)

    records, missing = {}, []
    for key in sorted(registry):
        rec = per_cap.get(key)
        if rec is None:
            missing.append(key)
            rec = {
                "reached": False,
                "judged": 0,
                "open_defects": 0,
                "severities": [],
                "pins": [],
                "fix_minutes": 0,
            }
        # a pin is only a pin if the file is really there
        pins = [p for p in rec.get("pins", []) if (root / p).exists()]
        dropped = set(rec.get("pins", [])) - set(pins)
        if dropped:
            print(
                f"  refusing pin(s) that do not exist for {key}: {sorted(dropped)}", file=sys.stderr
            )
        extra = later.get(key) or {"pin_tests": [], "sabotage_verified": False}
        # The census order is kept so a run with no later evidence reproduces the
        # ledger byte for byte; files named only by later pins follow, sorted.
        for f in sorted({t.split("::", 1)[0] for t in extra["pin_tests"]}):
            if f not in pins:
                pins.append(f)
        batch = assign_batch(rec, pins)
        verified = bool(extra["sabotage_verified"]) and batch == "BGL-A"
        if extra["sabotage_verified"] and not verified:
            # Not a refusal: the evidence may be sound, but Stage 4 counts BGL-A pins,
            # and a defect or an unreached capability is not promoted by a pin.
            print(
                f"  {key} has a recorded sabotage but is {batch}, so it is not counted "
                "as sabotage-verified",
                file=sys.stderr,
            )
        records[key] = {
            "batch": batch,
            "shared_with": sorted(rec.get("shared_with", [])),
            "reached": bool(rec.get("reached", False)),
            "judged": int(rec.get("judged", 0)),
            "open_defects": int(rec.get("open_defects", 0)),
            "severities": sorted(rec.get("severities", [])),
            "pins": pins,
            "pin_tests": list(extra["pin_tests"]),
            "sabotage_verified": verified,
            "fix_minutes": int(rec.get("fix_minutes", 0)),
        }

    if missing:
        print(
            f"  {len(missing)} registered capabilities have NO evidence entry; "
            f"recorded as BGL-C UNPROVEN: {missing[:5]}{'...' if len(missing) > 5 else ''}",
            file=sys.stderr,
        )

    # The date the COUNTS are true for, which is NOT the census date. The census
    # of MEASURED_ON reproduced far more than what remains; every fix wave since
    # changed the counts and not the census. A consumer given only one date
    # attaches it to whatever number is nearest, which is how a reader concludes
    # the census found 12 when it found 157. Derived from the evidence, never
    # typed: with no stage recorded it falls back to the census date, which is
    # then genuinely the right answer. A later pin file moves the counts too, so
    # its date counts once one of its rows was accepted.
    _stage_dates = [
        evidence[k]["date"]
        for k in evidence
        if k.startswith("stage") and isinstance(evidence.get(k), dict) and evidence[k].get("date")
    ]
    _dates = _stage_dates + later_dates
    counts_as_of = max(_dates) if _dates else evidence["measured_on"]
    return records, refusals, counts_as_of


def build(root: Path = ROOT, registry=None) -> tuple[str, dict, list[str]]:
    if registry is None:
        from vfairness._registry import CAPABILITY_REGISTRY

        registry = CAPABILITY_REGISTRY
    records, refusals, counts_as_of = compute_records(root, registry)

    body = [
        (root / HEADER.relative_to(ROOT)).read_text(encoding="utf-8").rstrip(),
        "",
        "",
        f'#: The date the counts below are true for. NOT ``MEASURED_ON``.\nCOUNTS_AS_OF = "{counts_as_of}"',
        "",
        "# Generated by scripts/beta_go_live_ledger.py from",
        "# docs/beta-go-live-census-2026-09-11.json and docs/census-pins-*.json.",
        "# Do not hand-edit: change the evidence and regenerate, so the claim and",
        "# the record cannot drift.",
        "CAPABILITY_PROOF: dict[str, ProofRecord] = {",
    ]
    for key, r in records.items():
        body.append(f'    "{key}": {{')
        body.append(f'        "batch": "{r["batch"]}",')
        body.append(f'        "shared_with": {r["shared_with"]!r},')
        body.append(f'        "reached": {r["reached"]},')
        body.append(f'        "judged": {r["judged"]},')
        body.append(f'        "open_defects": {r["open_defects"]},')
        body.append(f'        "severities": {r["severities"]!r},')
        body.append(f'        "pins": {r["pins"]!r},')
        body.append(f'        "pin_tests": {r["pin_tests"]!r},')
        body.append(f'        "sabotage_verified": {r["sabotage_verified"]},')
        body.append(f'        "fix_minutes": {r["fix_minutes"]},')
        body.append("    },")
    body.append("}")
    body.append("")
    body.append("")
    body.append("def proof_status(dispatch_key: str) -> ProofRecord | None:")
    body.append('    """Return the Beta Go-Live proof record for a capability, or None.')
    body.append("")
    body.append("    ``None`` means the key is not a registered capability. It does NOT")
    body.append('    mean "clean": an unproven capability has a record whose batch is')
    body.append("    ``BGL-C``. Never collapse the two.")
    body.append('    """')
    body.append("    return CAPABILITY_PROOF.get(dispatch_key)")
    body.append("")
    body.append("")
    body.append("def proof_summary() -> dict[str, int]:")
    body.append('    """Count of capabilities per batch. The table in the docs is this.')
    body.append("")
    body.append("    The values sum to the number of capabilities, one batch each. Stage 4")
    body.append("    progress is a count WITHIN BGL-A, so it is ``sabotage_summary()`` rather")
    body.append("    than a key here, where it would be counted twice.")
    body.append('    """')
    body.append("    out = {b: 0 for b in PROOF_BATCHES}")
    body.append("    for rec in CAPABILITY_PROOF.values():")
    body.append('        out[rec["batch"]] = out.get(rec["batch"], 0) + 1')
    body.append("    return out")
    body.append("")
    body.append("")
    body.append("def sabotage_summary() -> dict[str, int]:")
    body.append('    """Stage 4 progress: BGL-A capabilities whose pin was proven able to fail.')
    body.append("")
    body.append("    ``sabotage_verified`` counts those with a recorded sabotage that went red;")
    body.append("    ``not_sabotage_verified`` is the rest of BGL-A, whose pin exists and has")
    body.append("    never been shown able to fail. That is unknown, not failed.")
    body.append('    """')
    body.append('    proven = [r for r in CAPABILITY_PROOF.values() if r["batch"] == "BGL-A"]')
    body.append('    verified = sum(1 for r in proven if r["sabotage_verified"] is True)')
    body.append("    return {")
    body.append('        "BGL-A": len(proven),')
    body.append('        "sabotage_verified": verified,')
    body.append('        "not_sabotage_verified": len(proven) - verified,')
    body.append("    }")
    body.append("")
    text = "\n".join(body)
    # Run the project formatter over the generated text before it is compared or
    # written. Without this, --check diffs the generator's raw repr() against a
    # file ruff has since reformatted, and reports a stale ledger on every run
    # while nothing has actually changed. A gate that cries wolf gets muted.
    return _ruff_format(text), records, refusals


def _ruff_format(text: str) -> str:
    """Format generated source with the project's formatter, or return it as-is.

    Falling back rather than failing is deliberate: an environment without ruff
    should still be able to regenerate the ledger. The staleness test runs in an
    environment that HAS ruff, so drift is still caught where it matters.
    """
    import shutil
    import subprocess

    ruff = shutil.which("ruff") or str(ROOT / ".venv" / "bin" / "ruff")
    if not Path(ruff).exists():
        return text
    try:
        proc = subprocess.run(
            [ruff, "format", "-", "--stdin-filename", "_proof_status.py"],
            input=text,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return text
    return proc.stdout if proc.returncode == 0 and proc.stdout else text


def _semantically_equal(a: str, b: str) -> bool:
    """True if two sources differ only in formatting."""
    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return False


def main(argv: list[str] | None = None, root: Path = ROOT, registry=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the committed ledger differs from the evidence, or evidence is refused",
    )
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT / "src"))
    text, records, refusals = build(root, registry)
    ledger = root / LEDGER.relative_to(ROOT)

    # REFUSED EVIDENCE FAILS BOTH MODES. Refused rows are already left out of the
    # records, so the regenerated text alone would compare equal to a ledger
    # written the same way, and --check would go green over a file it had just
    # thrown away. The refusal itself has to be the failure.
    for line in refusals:
        print(f"  REFUSED {line}", file=sys.stderr)
    if refusals:
        print(
            f"{len(refusals)} evidence row(s) refused; fix or remove them. "
            + ("" if args.check else "The ledger was NOT written."),
            file=sys.stderr,
        )
        return 1

    if args.check:
        current = ledger.read_text(encoding="utf-8") if ledger.exists() else ""
        # Compare the PARSED form, not the raw text. Comparing text makes the gate
        # depend on whether ruff happened to be on PATH in this environment, so it
        # would pass locally and fail in a CI job with a leaner install while
        # nothing had actually changed. An AST comparison is blind to formatting
        # and catches every change that matters.
        if _semantically_equal(current, text):
            print("ledger is current")
            return 0
        print(
            "STALE: _proof_status.py does not match the evidence files.\n"
            "Run: python scripts/beta_go_live_ledger.py",
            file=sys.stderr,
        )
        return 1

    tmp = ledger.with_suffix(".py.tmp")
    # Exactly one trailing newline: ruff's output already ends in one, the
    # unformatted fallback does not, and "+ '\n'" on the former left a blank
    # last line that `ruff format --check` in CI refuses.
    tmp.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    tmp.replace(ledger)  # atomic: a concurrent reader never sees a partial file

    counts: dict[str, int] = {}
    for r in records.values():
        counts[r["batch"]] = counts.get(r["batch"], 0) + 1
    for b in sorted(counts):
        print(f"  {b}: {counts[b]}")
    verified = sum(1 for r in records.values() if r["sabotage_verified"])
    print(f"  BGL-A sabotage-verified: {verified} of {counts.get('BGL-A', 0)}")
    print(f"  wrote {ledger.relative_to(root)} ({len(records)} capabilities)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
