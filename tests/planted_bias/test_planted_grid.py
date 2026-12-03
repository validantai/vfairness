"""The full planted-bias grid (G-54). Selected only with ``pytest -m planted``.

Re-runs every case at the published seed counts and compares the outcome with
``docs/detector-validation.json``: every check must land on the same side of its
bound, and every published rate must be reproduced within Monte Carlo error. A
detector change that moves a number fails here until the JSON is regenerated
with ``python -m tests.planted_bias.runner --write``, which is the point: the
published validation state can never describe code that no longer exists.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import pytest

from . import runner as R

pytestmark = pytest.mark.planted

PUBLISHED = Path(__file__).resolve().parents[2] / "docs" / "detector-validation.json"


def _rates(node: Any, path: str = "") -> Iterator[Tuple[str, Dict[str, Any]]]:
    if isinstance(node, dict):
        if set(node) >= {"k", "n", "rate", "ci95"}:
            yield path, node
            return
        for k, v in node.items():
            yield from _rates(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _rates(v, f"{path}[{i}]")


@pytest.fixture(scope="module")
def fresh() -> Dict[str, Any]:
    return R.run(scale=1.0, log=False)


def test_every_check_lands_where_published(fresh):
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    moved = []
    for cid, case in fresh["cases"].items():
        old = {c["id"]: c["passed"] for c in published["cases"][cid]["checks"]}
        for c in case["checks"]:
            if old.get(c["id"]) != c["passed"]:
                moved.append(f"{cid}.{c['id']}: published {old.get(c['id'])}, now {c['passed']}")
    assert not moved, "regenerate docs/detector-validation.json: " + "; ".join(moved)


def test_every_rate_is_reproduced_within_monte_carlo_error(fresh):
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    old = dict(_rates(published["cases"]))
    far = []
    for path, r in _rates(fresh["cases"]):
        o = old.get(path)
        if o is None or r["n"] == 0 or o["n"] == 0:
            continue
        p = (r["k"] + o["k"]) / (r["n"] + o["n"])
        se = math.sqrt(max(p * (1 - p), 0.25 / (r["n"] + o["n"])) * (1 / r["n"] + 1 / o["n"]))
        if abs(r["rate"] - o["rate"]) > 4 * se:
            far.append(f"{path}: {o['rate']} -> {r['rate']}")
    assert not far, f"{len(far)} rate(s) moved beyond Monte Carlo error, first: {far[:5]}"
