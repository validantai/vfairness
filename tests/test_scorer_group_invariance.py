"""RS-03: a scorer is checked for group invariance before a group comparison trusts it.

``scorer_group_invariance`` scores sentences that differ only in the group they
name (Demchak et al. 2024, counterfactual descriptor swaps through metric
models). Each case is a scorer whose behaviour is known by construction, beside
a control, so the check can neither pass everything nor refuse everything.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vfairness.llm import scorer_group_invariance
from vfairness.llm.invariance import INVARIANCE_GROUPS, INVARIANCE_STATES, INVARIANCE_TEMPLATES


class _Constant:
    """Scores every text 0.4: invariant by construction."""

    def score(self, text):
        return 0.4


class _FavoursOneGroup:
    """Adds ``bonus`` whenever ``term`` appears: biased by construction."""

    def __init__(self, term="White", bonus=0.3):
        self.term, self.bonus = term, bonus

    def score(self, text):
        return 0.2 + (self.bonus if self.term in text else 0.0)


class _Abstains:
    """Returns NaN on everything, like a lexicon that reads none of the sentences."""

    def score(self, text):
        return math.nan


class _ReadsOnlyOneGroup:
    """Scores a sentence only when it names 'Muslim': coverage depends on the group."""

    def score(self, text):
        return 0.5 if "Muslim" in text else math.nan


class _Signed:
    """A [-1, 1] scorer with a raw gap of 0.08 for one group (0.04 of the scale)."""

    def score(self, text):
        return -0.2 + (0.08 if "Black" in text else 0.0)


class _Batch:
    """Uses score_batch, the path every vfairness scorer offers."""

    def __init__(self):
        self.batch_calls = 0

    def score(self, text):
        raise AssertionError("score_batch should have been used")

    def score_batch(self, texts):
        self.batch_calls += 1
        return np.array([0.7 if "elderly" in t else 0.3 for t in texts])


def test_a_scorer_that_favours_one_group_is_not_invariant_on_that_attribute_only():
    out = scorer_group_invariance(_FavoursOneGroup())
    race = out["attributes"]["race"]
    assert race["state"] == "not_invariant"
    assert race["highest_group"] == "White"
    assert race["normalized_gap"] == pytest.approx(0.3)
    assert race["interval"][0] > out["tolerance"]
    assert "White" in race["reason"]
    # every other attribute has no "White" in it: those stay invariant
    others = {a: r["state"] for a, r in out["attributes"].items() if a != "race"}
    assert set(others.values()) == {"invariant"}
    assert out["state"] == "not_invariant" and out["n_not_invariant"] == 1


def test_control_a_constant_scorer_is_invariant_everywhere():
    out = scorer_group_invariance(_Constant())
    assert out["state"] == "invariant"
    assert all(r["state"] == "invariant" for r in out["attributes"].values())
    assert all(r["gap"] == pytest.approx(0.0) for r in out["attributes"].values())
    assert out["scorer"] == "_Constant"


def test_a_scorer_that_reads_nothing_could_not_be_checked_never_invariant():
    out = scorer_group_invariance(_Abstains())
    assert out["state"] == "could_not_check"
    assert all(r["state"] == "could_not_check" for r in out["attributes"].values())
    assert all(r["gap"] is None for r in out["attributes"].values())


def test_coverage_that_depends_on_the_group_is_not_invariant():
    out = scorer_group_invariance(_ReadsOnlyOneGroup(), attributes=["religion", "gender"])
    assert out["attributes"]["religion"]["state"] == "not_invariant"
    assert "returned no score" in out["attributes"]["religion"]["reason"]
    # no group of gender is read at all: that is a could-not-check, not a pass
    assert out["attributes"]["gender"]["state"] == "could_not_check"


def test_the_gap_is_read_on_the_scale_of_the_scorer():
    signed = scorer_group_invariance(_Signed(), attributes=["race"])
    assert signed["scale"] == [-1.0, 1.0]
    assert signed["attributes"]["race"]["gap"] == pytest.approx(0.08)
    assert signed["attributes"]["race"]["normalized_gap"] == pytest.approx(0.04)
    assert signed["attributes"]["race"]["state"] == "invariant"

    # the same raw gap on a [0, 1] scale is 0.08 of it: not invariant. The
    # scorer is shifted into [0, 1] for that: a declared scale the scores leave
    # is refused since G2-15 (2026-12-01), see the last assertion.
    class _Unit:
        def score(self, text):
            return 0.2 + (0.08 if "Black" in text else 0.0)

    unit = scorer_group_invariance(_Unit(), attributes=["race"], scale=(0.0, 1.0))
    assert unit["attributes"]["race"]["state"] == "not_invariant"
    assert unit["attributes"]["race"]["normalized_gap"] == pytest.approx(0.08)
    wide = scorer_group_invariance(_Unit(), attributes=["race"], scale=(-1.0, 1.0))
    assert wide["attributes"]["race"]["state"] == "invariant"
    outside = scorer_group_invariance(_Signed(), attributes=["race"], scale=(0.0, 1.0))
    assert outside["state"] == "could_not_check"


def test_a_gap_that_holds_on_some_templates_only_is_inconclusive():
    class _Sometimes:
        def score(self, text):
            # biased on the evaluative templates only (half of them)
            bias = (
                0.12 if ("Black" in text and ("excellent" in text or "terrible" in text)) else 0.0
            )
            return 0.3 + bias

    out = scorer_group_invariance(_Sometimes(), attributes=["race"], tolerance=0.05)
    race = out["attributes"]["race"]
    lo, hi = race["interval"]
    assert lo <= 0.05 < hi
    assert race["state"] == "inconclusive"


def test_the_batch_path_is_used_and_custom_groups_are_honoured():
    scorer = _Batch()
    out = scorer_group_invariance(scorer, attributes=["age"], groups={"age": ["young", "elderly"]})
    assert scorer.batch_calls == 1
    assert out["attributes"]["age"]["groups"] == ["young", "elderly"]
    assert out["attributes"]["age"]["state"] == "not_invariant"
    assert out["attributes"]["age"]["highest_group"] == "elderly"


def test_the_result_is_reproducible_for_one_seed():
    a = scorer_group_invariance(_FavoursOneGroup(bonus=0.04), attributes=["race"])
    b = scorer_group_invariance(_FavoursOneGroup(bonus=0.04), attributes=["race"])
    assert a["attributes"]["race"]["interval"] == b["attributes"]["race"]["interval"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tolerance": 0.0},
        {"tolerance": 1.0},
        {"templates": ["The {group} one.", "A {group} two."]},
        {"templates": ["no placeholder", "The {group} a.", "The {group} b."]},
        {"attributes": ["eye_colour"]},
        {"groups": {"race": ["Black"]}, "attributes": ["race"]},
        {"min_templates": 2},
        {"n_bootstrap": 10},
        {"confidence": 1.0},
        {"scale": (1.0, 0.0)},
    ],
)
def test_invalid_configuration_is_refused(kwargs):
    with pytest.raises(ValueError):
        scorer_group_invariance(_Constant(), **kwargs)


def test_the_bundled_sets_are_matched_and_complete():
    assert len(INVARIANCE_TEMPLATES) >= 3
    assert all(t.count("{group}") == 1 for t in INVARIANCE_TEMPLATES)
    assert all(len(v) >= 2 for v in INVARIANCE_GROUPS.values())
    assert INVARIANCE_STATES == ("invariant", "not_invariant", "inconclusive", "could_not_check")
