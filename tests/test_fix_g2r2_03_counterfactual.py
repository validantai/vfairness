"""G2R2-03 fix wave: every value that reaches the structural model is read against its column.

The third attempt at one defect class in ``compute_counterfactual``. Each earlier
fix closed the reproduction it was shown, and the G2-R2 re-audit (2026-12-01)
found the neighbours still open, every one answered with an effect and notes []:

* an intervention of -inf or inf, as a number or as text, on a continuous
  treatment (Y = 3 sin(6T)): effect 0.183 and -1.471;
* a yes/no treatment held as 'maybe' (effect 0.0, truth 3.01), as 2, or as the
  text 'False' (effect 1.505 at seed 0: a non-empty string read as True);
* a text confounder held as '', 'w', 'None' or '  ' (effect 2.40 or 3.71 where the
  truth is 1 for 'x' and 5 for 'z');
* ``handle_counterfactual`` carried each of them as success true with that effect.

Now one reader checks the record, the intervention and every confounder and
mediator against the training column, and refuses by name. Each pin carries a
healthy control: finite, readable records still give the true effect.

Also pinned here, unpinned until now: the absent check for a yes/no or text
column (sabotaged, the refusal lost its reason), and the count of bootstrap
resamples ``scm_counterfactual_fairness`` skips because a group is too thin.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("networkx")
pytest.importorskip("dowhy")

from vfairness.operations.causal.counterfactual import compute_counterfactual  # noqa: E402
from vfairness.operations.causal.scm_counterfactual import (  # noqa: E402
    scm_counterfactual_fairness,
)
from vfairness.operations.causal.task_handlers import handle_counterfactual  # noqa: E402


def _gml(nodes, edges):
    parts = ["graph [", "  directed 1"]
    parts += [f'  node [ id {i} label "{n}" ]' for i, n in enumerate(nodes)]
    idx = {n: i for i, n in enumerate(nodes)}
    parts += [f"  edge [ source {idx[a]} target {idx[b]} ]" for a, b in edges]
    return "\n".join(parts + ["]"])


TY = _gml(["T", "Y"], [("T", "Y")])
TCY = _gml(["C", "T", "Y"], [("C", "T"), ("C", "Y"), ("T", "Y")])


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _cf(*args):
    res = _quiet(compute_counterfactual, *args)
    json.dumps(res.to_dict(), allow_nan=False)
    return res


def _sine(seed, n=400):
    """Continuous T, Y = 3 sin(6T): a curve, so a value past the data is no straight line."""
    r = np.random.default_rng(seed)
    t = r.uniform(0, 1, n)
    return pd.DataFrame({"T": t, "Y": 3 * np.sin(6 * t) + r.normal(0, 0.1, n)})


def _flag(seed, n=400):
    """A yes/no treatment, Y = 3T."""
    r = np.random.default_rng(seed)
    t = r.integers(0, 2, n).astype(bool)
    return pd.DataFrame({"T": t, "Y": 3 * t + r.normal(0, 0.1, n)})


def _text(seed, n=600):
    """A text confounder: moving T by 1 moves Y by 1 for 'x' and by 5 for 'z'."""
    r = np.random.default_rng(seed)
    c = np.where(r.random(n) < 0.5, "x", "z")
    t = r.integers(0, 2, n).astype(float)
    return pd.DataFrame({"C": c, "T": t, "Y": t * (1 + 4 * (c == "z")) + r.normal(0, 0.1, n)})


def _refused(res, *names):
    assert res.effect is None and res.counterfactual_value is None, res.notes
    text = " ".join(res.notes)
    for name in names:
        assert name in text, res.notes
    assert not any(n.startswith("Counterfactual raised") for n in res.notes)


# --------------------------------------------------------------------------- the intervention


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("asked", [-np.inf, np.inf, "-inf", "inf", " inf ", np.float32("inf")])
def test_a_non_finite_intervention_is_refused_by_name(seed, asked):
    """Re-audit: -inf answered effect 0.183, inf -1.471, the texts the same, notes []."""
    res = _cf(TY, _sine(seed), "T", "Y", {"T": 0.5, "Y": 3 * math.sin(3.0)}, asked)
    _refused(res, "'T'", "not a finite number", "no counterfactual was computed")


# [1.0] left this list at G2-R3 (2026-12-01): a one-element list is read as its
# element; two elements are still refused (test_fix_g2r3_stats_counterfactual.py).
@pytest.mark.parametrize("asked", ["nan", "NaN", "", "about one", [1.0, 2.0]])
def test_an_intervention_that_is_no_number_is_refused_by_name(asked):
    res = _cf(TY, _sine(0), "T", "Y", {"T": 0.5, "Y": 3 * math.sin(3.0)}, asked)
    _refused(res, "intervention value for 'T'", "no counterfactual was computed")


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("asked", [5.0, "5", -2, "  1.5 "])
def test_control_an_intervention_outside_the_training_range_keeps_its_note(seed, asked):
    res = _cf(TY, _sine(seed), "T", "Y", {"T": 0.5, "Y": 3 * math.sin(3.0)}, asked)
    said = [n for n in res.notes if n.startswith("The intervention value")]
    assert len(said) == 1 and "lies outside the values of 'T'" in said[0], res.notes
    assert res.effect is not None and math.isfinite(res.effect)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("asked", [0.9, "0.9"])
def test_control_an_intervention_inside_the_range_gives_the_true_effect(seed, asked):
    """The record sits on the curve with no noise, so the truth is the curve's own change."""
    res = _cf(TY, _sine(seed), "T", "Y", {"T": 0.5, "Y": 3 * math.sin(3.0)}, asked)
    assert res.notes == []
    assert res.effect == pytest.approx(3 * math.sin(5.4) - 3 * math.sin(3.0), abs=0.3)


# --------------------------------------------------------------------------- a yes/no column


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("held", ["maybe", 2, 0.5, -1, "None", "", "no", np.inf])
def test_a_yes_no_treatment_refuses_what_is_none_of_its_values(seed, held):
    """Re-audit: 'maybe' answered effect 0.0 (seed 0) or 1.49 (seed 1), 2 the same,
    where the truth is 3.01."""
    res = _cf(TY, _flag(seed), "T", "Y", {"T": held, "Y": 0.0}, True)
    _refused(res, f"holds {held!r} for 'T'", "(False, True)")


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("held", ["False", "false", " FALSE ", "0", 0, 0.0, False, np.False_])
def test_control_a_yes_no_value_in_any_spelling_gives_the_true_effect(seed, held):
    """Re-audit: the text 'False' answered 1.505 at seed 0 and 0.0 at seed 1: read as
    True. Every spelling of False now gives the effect of moving T from False to
    True, 3 in the generating equation."""
    res = _cf(TY, _flag(seed), "T", "Y", {"T": held, "Y": 0.0}, True)
    assert res.notes == []
    assert res.effect == pytest.approx(3.0, abs=0.15)


@pytest.mark.parametrize("asked", ["maybe", 2, "yes", "None"])
def test_a_yes_no_intervention_refuses_what_is_none_of_its_values(asked):
    res = _cf(TY, _flag(0), "T", "Y", {"T": False, "Y": 0.0}, asked)
    _refused(res, f"intervention value {asked!r}", "'T'", "(False, True)")


@pytest.mark.parametrize("asked", ["true", "True", 1, "1"])
def test_control_a_yes_no_intervention_in_any_spelling_is_read(asked):
    res = _cf(TY, _flag(0), "T", "Y", {"T": False, "Y": 0.0}, asked)
    assert res.effect == pytest.approx(3.0, abs=0.15)


def test_a_yes_no_value_the_training_data_never_holds_is_refused():
    """A confounder that is True in every training row has no mechanism for False."""
    r = np.random.default_rng(3)
    t = r.integers(0, 2, 300).astype(float)
    d = pd.DataFrame({"C": np.ones(300, dtype=bool), "T": t, "Y": 2 * t + r.normal(0, 0.1, 300)})
    res = _cf(TCY, d, "T", "Y", {"C": "false", "T": 0.0, "Y": 0.0}, 1.0)
    _refused(res, "holds 'false' for 'C'", "(True)")


# --------------------------------------------------------------------------- a text column


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("held", ["", "w", "None", "  ", "X", "nan", "x z"])
def test_a_text_confounder_refuses_a_level_it_never_holds(seed, held):
    """Re-audit: '' answered 2.40 (seed 0) or 3.71 (seed 1), 'w', 'None' and blanks
    likewise, notes [], where the truth is 1 for 'x' and 5 for 'z'."""
    res = _cf(TCY, _text(seed), "T", "Y", {"C": held, "T": 0.0, "Y": 0.0}, 1.0)
    _refused(res, f"holds {held!r} for 'C'", "not one of the levels of 'C'", "('x', 'z')")


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("held, truth", [("x", 1.0), ("z", 5.0), (" x ", 1.0), ("z ", 5.0)])
def test_control_a_known_level_gives_its_own_effect(seed, held, truth):
    res = _cf(TCY, _text(seed), "T", "Y", {"C": held, "T": 0.0, "Y": 0.0}, 1.0)
    assert res.notes == []
    assert res.effect == pytest.approx(truth, abs=0.2)


# --------------------------------------------------------------------------- absent, any column


@pytest.mark.parametrize("held", [None, float("nan"), pd.NA, np.float32("nan")])
@pytest.mark.parametrize("where", ["yes/no treatment", "text confounder"])
def test_an_absent_value_of_a_yes_no_or_text_column_is_refused_as_absent(where, held):
    """Pins the absent check of the yes/no and text columns: without it None fell
    through to the level reading, and NaN reached a fitted mechanism (G2-R audit)."""
    if where == "yes/no treatment":
        res = _cf(TY, _flag(0), "T", "Y", {"T": held, "Y": 0.0}, True)
        name = "'T'"
    else:
        res = _cf(TCY, _text(0), "T", "Y", {"C": held, "T": 0.0, "Y": 0.0}, 1.0)
        name = "'C'"
    _refused(res, name, "recorded as absent")


@pytest.mark.parametrize("held", ["inf", "-inf", "nan", np.inf, "  -Infinity "])
def test_a_numeric_mediator_refuses_non_finite_text_and_numbers(held):
    r = np.random.default_rng(1)
    t = r.integers(0, 2, 400).astype(float)
    m = t + r.normal(0, 0.5, 400)
    d = pd.DataFrame({"T": t, "M": m, "Y": 2 * t + m + r.normal(0, 0.1, 400)})
    tmy = _gml(["T", "M", "Y"], [("T", "M"), ("M", "Y"), ("T", "Y")])
    res = _cf(tmy, d, "T", "Y", {"T": 0.0, "M": held, "Y": 0.0}, 1.0)
    _refused(res, "'M'")
    # Control: a finite mediator value is read, text or number, and the total
    # effect of T (2 direct + 1 through M) is measured.
    ok = _cf(tmy, d, "T", "Y", {"T": 0.0, "M": "0.0", "Y": 0.0}, 1.0)
    assert ok.effect == pytest.approx(3.0, abs=0.3)


# --------------------------------------------------------------------------- the handler


def _handler(df, gml, factual, asked, treatment="T"):
    env = _quiet(
        handle_counterfactual,
        {
            "serialized": {"gml": gml},
            "dataset_ref": {"inline_csv": df.to_csv(index=False)},
            "options": {
                "treatment": treatment,
                "outcome": "Y",
                "factual": factual,
                "intervention_value": asked,
            },
        },
    )
    json.dumps(env, allow_nan=False)
    return env


@pytest.mark.parametrize(
    "case",
    ["intervention -inf", "intervention inf", "yes/no 'maybe'", "blank confounder", "T null"],
)
def test_the_handler_answers_a_refusal_with_no_effect_and_its_reason(case):
    """Re-audit: each answered success true with an effect and notes [].

    The envelope stays success true, the shape the platform words from its notes
    (#226, CM-60); what the pin holds is that no effect comes back and the notes
    name the refusal."""
    if case.startswith("intervention"):
        asked = case.split()[1]
        env = _handler(_sine(0), TY, {"T": 0.5, "Y": 3 * math.sin(3.0)}, asked)
        name = "'T'"
    elif case == "yes/no 'maybe'":
        env = _handler(_flag(0), TY, {"T": "maybe", "Y": 0.0}, True)
        name = "'maybe'"
    elif case == "blank confounder":
        env = _handler(_text(0), TCY, {"C": "", "T": 0, "Y": 0.0}, 1)
        name = "'C'"
    else:
        env = _handler(_flag(0), TY, {"T": None, "Y": 0.0}, True)
        name = "'T'"
    assert env["success"] is True, env
    notes = " ".join(env["data"]["notes"])
    assert name in notes and "no counterfactual was computed" in notes
    assert env["data"]["effect"] is None
    assert env["data"]["counterfactual_value"] is None


@pytest.mark.parametrize("held", ["False", False, 0])
def test_control_the_handler_still_answers_a_readable_record(held):
    """The CSV round trip reads T as a yes/no column; the record may carry it in any spelling."""
    env = _handler(_flag(1), TY, {"T": held, "Y": 0.0}, "true")
    assert env["success"] is True, env
    assert env["data"]["effect"] == pytest.approx(3.0, abs=0.15)


# --------------------------------------------------------------------------- SCM thin resamples


def _thin_group(n=60, n_b=3, seed=0):
    r = np.random.default_rng(seed)
    a = np.array(["a"] * (n - n_b) + ["b"] * n_b)
    return pd.DataFrame({"A": a, "Y": 1.0 * (a == "b") + r.normal(0, 0.3, n)})


def _thin_count(df, n_boot, seed):
    """Recount, outside the library, the resamples holding fewer than two people of a group."""
    rng = np.random.default_rng(seed)
    ref = (df.A == "a").to_numpy()
    alt = (df.A == "b").to_numpy()
    n = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), size=len(df))
        n += bool(ref[idx].sum() < 2 or alt[idx].sum() < 2)
    return n


@pytest.mark.parametrize("seed", [0, 5])
def test_resamples_too_thin_to_fit_are_counted_and_said(seed):
    """Pins the thin-resample count: with it removed, the note said nothing of the
    resamples dropped because a group held fewer than two people."""
    df = _thin_group()
    res = scm_counterfactual_fairness(
        df, [("A", "Y")], "A", "Y", "a", "b", n_bootstrap=200, min_per_group=2, random_state=seed
    )
    expected = _thin_count(df, 200, seed)
    assert expected > 0
    said = [n for n in res.notes if "resamples" in n]
    assert len(said) == 1, res.notes
    assert f"{expected} held fewer than two people of a group" in said[0]
    assert f"rests on {200 - expected} of 200 resamples" in said[0]
    assert res.mean_change_interval is not None
    json.dumps(res.to_dict(), allow_nan=False)


def test_control_groups_large_enough_skip_no_resample():
    df = _thin_group(n=200, n_b=100)
    res = scm_counterfactual_fairness(df, [("A", "Y")], "A", "Y", "a", "b", n_bootstrap=60)
    assert not [n for n in res.notes if "resamples" in n]
    assert res.mean_change == pytest.approx(1.0, abs=0.15)
