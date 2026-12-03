"""G2-R3 re-audit: compute_counterfactual checks every mechanism input, not only the treatment.

The G2-R2 fix read every value against its column, and the same class stayed open
one variable over (G2-R3, 2026-12-01):

* a confounder held as 5.0 where the training data spans 0 to 1 was answered
  effect -0.764 (truth -1.778) with notes [], and a mediator held as 40 where it
  spans -2 to 2 effect 6.69 to 9.19 (truth 6.80), while the same extrapolation on
  the treatment was said; ``handle_counterfactual`` carried it as success true
  with notes [];
* a 0/1 integer treatment set to 0.5, a value no row held, was answered 1.501
  with notes [];
* ``np.array([0.9])`` was refused as "holds a ndarray" while 0.9 was read.

Now one check (``_support``) covers the intervention and every numeric record
value that feeds a fitted mechanism: outside the training range it is computed
and noted, inside the range but between the levels of a column that is a set of
levels it is refused. Healthy controls: an in-range confounder and an unseen
interior value of a continuous treatment are still answered without a note.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("networkx")
pytest.importorskip("dowhy")

from vfairness.operations.causal.counterfactual import (  # noqa: E402
    _is_continuous,
    compute_counterfactual,
)
from vfairness.operations.causal.task_handlers import handle_counterfactual  # noqa: E402


def _gml(nodes, edges):
    parts = ["graph [", "  directed 1"]
    parts += [f'  node [ id {i} label "{n}" ]' for i, n in enumerate(nodes)]
    idx = {n: i for i, n in enumerate(nodes)}
    parts += [f"  edge [ source {idx[a]} target {idx[b]} ]" for a, b in edges]
    return "\n".join(parts + ["]"])


TY = _gml(["T", "Y"], [("T", "Y")])
CTY = _gml(["C", "T", "Y"], [("C", "T"), ("C", "Y"), ("T", "Y")])
TMY = _gml(["T", "M", "Y"], [("T", "M"), ("M", "Y"), ("T", "Y")])

EXTRAPOLATES = "by extrapolating the fitted mechanism beyond the data it was fitted on"


def _cf(*args, **kwargs):
    np.random.seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = compute_counterfactual(*args, **kwargs)
    json.dumps(r.to_dict(), allow_nan=False)
    return r


def _confounded(seed=0, n=600):
    rng = np.random.default_rng(seed)
    C, T = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    return pd.DataFrame({"C": C, "T": T, "Y": 3 * T * np.sin(6 * C) + rng.normal(0, 0.05, n)})


def _record(c):
    return {"C": c, "T": 0.2, "Y": 3 * 0.2 * np.sin(6 * c)}


@pytest.mark.parametrize("c", [5.0, -3.0, 1.5])
def test_a_confounder_outside_its_training_range_is_said(c):
    r = _cf(CTY, _confounded(), "T", "Y", _record(c), 0.8)
    assert r.effect is not None
    hits = [n for n in r.notes if "'C'" in n and EXTRAPOLATES in n]
    assert len(hits) == 1, r.notes
    assert f"The factual value {c!r} of 'C' lies outside" in hits[0]


def test_a_confounder_inside_its_range_is_answered_without_a_note():
    r = _cf(CTY, _confounded(), "T", "Y", _record(0.25), 0.8)
    assert r.notes == []
    # Truth: 3 (0.8 - 0.2) sin(1.5) = 1.795.
    assert r.effect == pytest.approx(3 * 0.6 * np.sin(1.5), abs=0.15)


def test_a_mediator_outside_its_training_range_is_said():
    rng = np.random.default_rng(0)
    T = rng.uniform(0, 1, 600)
    M = 2 * np.sin(6 * T) + rng.normal(0, 0.05, 600)
    d = pd.DataFrame({"T": T, "M": M, "Y": M**2 + T + rng.normal(0, 0.05, 600)})
    r = _cf(TMY, d, "T", "Y", {"T": 0.2, "M": 40.0, "Y": 1600.2}, 0.3)
    assert r.effect is not None
    assert any("'M'" in n and EXTRAPOLATES in n for n in r.notes), r.notes
    # Control: the mediator inside its range carries no note.
    m = 2 * np.sin(1.2)
    r = _cf(TMY, d, "T", "Y", {"T": 0.2, "M": m, "Y": m**2 + 0.2}, 0.3)
    assert r.notes == [] and r.effect is not None


def test_the_json_door_carries_the_confounder_note():
    d = _confounded()
    payload = {
        "serialized": {"gml": CTY},
        "dataset_ref": {"inline_csv": d.to_csv(index=False)},
        "options": {
            "treatment": "T",
            "outcome": "Y",
            "factual": {"C": "5.0", "T": 0.2, "Y": 3 * 0.2 * np.sin(30.0)},
            "intervention_value": 0.8,
        },
    }
    np.random.seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = handle_counterfactual(payload)
    json.dumps(env, allow_nan=False)
    assert any("'C'" in n and EXTRAPOLATES in n for n in env["data"]["notes"])
    payload["options"]["factual"] = {"C": 0.25, "T": 0.2, "Y": 3 * 0.2 * np.sin(1.5)}
    np.random.seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = handle_counterfactual(payload)
    assert env["success"] is True and env["data"]["notes"] == []


def _binary(dtype, seed=0, n=500):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 2, n)
    return pd.DataFrame({"T": t.astype(dtype), "Y": 3 * t + rng.normal(0, 0.1, n)})


@pytest.mark.parametrize("dtype", [int, np.int8, float])
@pytest.mark.parametrize("iv", [0.5, 0.25, "0.5", np.float32(0.75)])
def test_a_value_between_the_levels_of_a_0_1_treatment_is_refused(dtype, iv):
    r = _cf(TY, _binary(dtype), "T", "Y", {"T": 0, "Y": 0.0}, iv)
    assert r.effect is None and r.counterfactual_value is None
    assert any("is not one of the levels of 'T'" in n for n in r.notes), r.notes


@pytest.mark.parametrize("dtype", [int, float])
def test_the_record_s_own_treatment_between_levels_is_refused(dtype):
    r = _cf(TY, _binary(dtype), "T", "Y", {"T": 0.5, "Y": 1.5}, 1)
    assert r.effect is None
    assert any("The factual record holds 0.5 for 'T'" in n for n in r.notes), r.notes


@pytest.mark.parametrize("iv", [1, True, 1.0, "1", np.int64(1)])
def test_a_level_of_a_0_1_treatment_is_still_read(iv):
    r = _cf(TY, _binary(int), "T", "Y", {"T": 0, "Y": 0.0}, iv)
    assert r.notes == []
    assert r.effect == pytest.approx(3.0, abs=0.1)


def test_a_count_treatment_reads_levels_refuses_gaps_and_notes_beyond():
    rng = np.random.default_rng(1)
    t = rng.integers(0, 5, 600)
    d = pd.DataFrame({"T": t, "Y": 2 * t + rng.normal(0, 0.1, 600)})
    r = _cf(TY, d, "T", "Y", {"T": 1, "Y": 2.0}, 3)
    assert r.notes == [] and r.effect == pytest.approx(4.0, abs=0.15)
    r = _cf(TY, d, "T", "Y", {"T": 1, "Y": 2.0}, 2.5)
    assert r.effect is None and any("not one of the levels" in n for n in r.notes)
    r = _cf(TY, d, "T", "Y", {"T": 1, "Y": 2.0}, 7)
    assert r.effect is not None
    assert any("The intervention value 7 lies outside" in n for n in r.notes)


@pytest.mark.parametrize("iv", [0.5, 0.123, 0.9])
def test_an_unseen_interior_value_of_a_continuous_treatment_is_answered(iv):
    rng = np.random.default_rng(0)
    T = rng.uniform(0, 1, 500)
    d = pd.DataFrame({"T": T, "Y": 3 * T + rng.normal(0, 0.1, 500)})
    assert not np.isclose(T, iv, atol=1e-9).any()
    r = _cf(TY, d, "T", "Y", {"T": 0.5, "Y": 1.5}, iv)
    assert r.notes == []
    assert r.effect == pytest.approx(3 * (iv - 0.5), abs=0.1)


def _continuous_data():
    rng = np.random.default_rng(0)
    T = rng.uniform(0, 1, 500)
    return pd.DataFrame({"T": T, "Y": 3 * T + rng.normal(0, 0.1, 500)})


@pytest.mark.parametrize(
    "iv",
    [np.array([0.9]), [0.9], (0.9,), pd.Series([0.9]), np.array([[0.9]]), [np.float32(0.9)]],
    ids=["array", "list", "tuple", "series", "2d", "list-f32"],
)
def test_a_one_element_array_is_read_as_its_element(iv):
    r = _cf(TY, _continuous_data(), "T", "Y", {"T": 0.5, "Y": 1.5}, iv)
    assert r.notes == []
    assert r.effect == pytest.approx(1.2, abs=0.1)


@pytest.mark.parametrize("iv", [np.array([0.2, 0.9]), [0.2, 0.9], np.array([])])
def test_more_or_fewer_than_one_element_is_still_refused(iv):
    r = _cf(TY, _continuous_data(), "T", "Y", {"T": 0.5, "Y": 1.5}, iv)
    assert r.effect is None
    assert any("which is not a number" in n for n in r.notes), r.notes


def test_a_one_element_record_value_is_read_as_its_element():
    r = _cf(CTY, _confounded(), "T", "Y", {**_record(0.25), "C": [0.25]}, 0.8)
    assert r.notes == []
    assert r.effect == pytest.approx(3 * 0.6 * np.sin(1.5), abs=0.15)


def test_the_continuity_rule_on_a_labelled_set():
    rng = np.random.default_rng(3)
    n = 400
    levels = {
        "0/1 int": rng.integers(0, 2, n),
        "0/1 float": rng.integers(0, 2, n).astype(float),
        "0/1 int8": rng.integers(0, 2, n).astype(np.int8),
        "count 0..4": rng.integers(0, 5, n),
        "rating 1..5": rng.integers(1, 6, n),
        "dose code 0/10/20": rng.choice([0, 10, 20], n),
    }
    scales = {
        "uniform": rng.uniform(0, 1, n),
        "normal": rng.normal(0, 1, n),
        "lognormal": rng.lognormal(0, 1, n),
        "exponential": rng.exponential(1, n),
        "age 18..80": rng.integers(18, 81, n),
        "price with cents": np.round(rng.uniform(1, 50, n), 2),
        "dose 0/0.5/1": rng.choice([0.0, 0.5, 1.0], n),
        "score 0..100": rng.integers(0, 101, n),
        "year": rng.integers(1990, 2025, n),
        "float with a nan": np.r_[rng.normal(size=n - 1), np.nan],
    }
    assert len(levels) + len(scales) == 16
    wrong = [k for k, v in levels.items() if _is_continuous(pd.Series(v))]
    wrong += [k for k, v in scales.items() if not _is_continuous(pd.Series(v))]
    assert wrong == []
