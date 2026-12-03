"""Pins for three top-level units that were honest but held by no test that could fail.

Each was graded SEMI-PROVEN: run, judged honest, and then left with no test that
goes red when the behaviour regresses. The tests below hold the refusal on the
input where nothing can be resolved or measured AND the exact answer on input
where something can, with the expected value worked out here rather than copied
from what the code returned.

    vfairness._names.resolve_attribute_key
    vfairness._not_assessed.warn_not_assessed
    vfairness.create_calibration_dashboard (the top-level lazy wrapper)
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import vfairness
from vfairness._names import resolve_attribute_key
from vfairness._not_assessed import warn_not_assessed

CATALOGUE = ["race", "gender", "national_origin", "age", "disability"]


# ---------------------------------------------------------------------------
# resolve_attribute_key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "column, expected",
    [
        # direct and case-folded
        ("race", "race"),
        ("Gender", "gender"),
        # a synonym of the whole name
        ("sex", "gender"),
        ("ethnicity", "race"),
        # whole-token containment of a catalogue key (the first fallback loop)
        ("applicant_race", "race"),
        ("national_origin_code", "national_origin"),
        # whole-token containment of a SYNONYM (the second fallback loop)
        ("sex_of_applicant", "gender"),
        ("applicantSex", "gender"),
        ("country_of_origin_flag", "national_origin"),
    ],
)
def test_resolve_attribute_key_answers_every_name_it_can_resolve(column, expected):
    """OVER-CORRECTION CONTROL, and the two fallback loops that no test reached.

    The names in the last five rows resolve ONLY through the longest-first loops,
    so a resolver that stopped at the direct and synonym lookups answers None for
    them and fails here.
    """
    assert resolve_attribute_key(column, CATALOGUE) == expected


def test_resolve_attribute_key_prefers_the_longest_key_it_contains():
    """'national_origin_code' contains both 'origin' and 'national_origin'. The
    longer key is the more specific claim and must win whatever the order the
    caller listed them in."""
    for catalogue in (["origin", "national_origin"], ["national_origin", "origin"]):
        assert resolve_attribute_key("national_origin_code", catalogue) == "national_origin"


@pytest.mark.parametrize(
    "column, catalogue",
    [
        # a fragment of a multi-word key is not the key
        ("origin", CATALOGUE),
        # a substring is not a token: 'average' and 'usage' contain 'age'
        ("average_spend", CATALOGUE),
        ("usage", CATALOGUE),
        # nothing in the catalogue at all
        ("zip_code", CATALOGUE),
        # a synonym whose target the caller's catalogue does not hold
        ("sex", ["race", "age"]),
        ("sex_of_applicant", ["race", "age"]),
        # no name, or no catalogue
        (None, CATALOGUE),
        (float("nan"), CATALOGUE),
        ("", CATALOGUE),
        ("race", []),
    ],
)
def test_resolve_attribute_key_refuses_with_an_explicit_none(column, catalogue):
    """The could-not-resolve answer is None, never a guess. A resolver that fell
    back to the first catalogue key, or matched on token OVERLAP, answers a key
    here that nobody's column carries."""
    assert resolve_attribute_key(column, catalogue) is None


# ---------------------------------------------------------------------------
# warn_not_assessed
# ---------------------------------------------------------------------------


def _a_site_that_could_not_check(measured, total):
    # stacklevel 3 is helper -> this body -> whoever called this function.
    warn_not_assessed(
        "Tracker.detect",
        measured=measured,
        total=total,
        unit="recorded turns had a finite disparity",
        requirement="Kendall's tau needs at least 3",
        reporting="trend='not_assessed'",
        instead_of="'stable'",
    )
    return None


@pytest.mark.parametrize("measured, total", [(0, 5), (2, 7), (1, 40)])
def test_warn_not_assessed_states_the_counts_and_both_values(measured, total):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _a_site_that_could_not_check(measured, total)
    assert len(caught) == 1
    w = caught[0]
    # A UserWarning is shown by default; a DeprecationWarning would be hidden from
    # every caller outside __main__, which is a refusal nobody sees.
    assert w.category is UserWarning
    text = str(w.message)
    assert text.startswith("Tracker.detect: ")
    assert f"only {measured} of {total} recorded turns had a finite disparity" in text
    assert "Kendall's tau needs at least 3" in text
    assert "Reporting trend='not_assessed' (could not check)" in text
    assert "NOT 'stable'" in text
    # It points at the caller of the public method, not at the helper or the site.
    assert w.filename == __file__


def test_warn_not_assessed_refuses_to_warn_without_its_counts():
    """Every argument is keyword-only and required, so a site cannot emit the vague
    'insufficient data' warning this helper exists to replace."""
    with pytest.raises(TypeError):
        warn_not_assessed(  # type: ignore[call-arg]
            "S", measured=1, total=2, unit="u", requirement="r", reporting="x"
        )


# ---------------------------------------------------------------------------
# vfairness.create_calibration_dashboard, through the top-level wrapper
# ---------------------------------------------------------------------------


def _ece(y, p, n_bins=10):
    # Equal-width bins, the last bin closed: computed here, not read back.
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += abs(y[mask].mean() - p[mask].mean()) * mask.sum()
    return total / len(y)


def _calibration_world():
    rng = np.random.default_rng(3)
    n = 400
    groups = np.array(["a"] * 200 + ["b"] * 200)
    p = rng.uniform(0.05, 0.95, n)
    # a is calibrated; b's true rate is half its score, so b is overconfident.
    y = (rng.uniform(size=n) < np.where(groups == "a", p, p * 0.5)).astype(int)
    return y, p, groups


def _summary_panel(fig):
    ax = fig.axes[-1]
    return [bar.get_height() for bar in ax.patches], [t.get_text() for t in ax.texts]


def test_the_top_level_dashboard_draws_the_measured_ece_disparity():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    y, p, groups = _calibration_world()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = vfairness.create_calibration_dashboard(y, p, groups, n_bins=10)
    heights, texts = _summary_panel(fig)
    overall = _ece(y, p)
    gap = abs(_ece(y[groups == "a"], p[groups == "a"]) - _ece(y[groups == "b"], p[groups == "b"]))
    assert heights == [pytest.approx(overall, abs=1e-9), pytest.approx(gap, abs=1e-9)]
    assert gap > 0.1, "the world must carry a real, findable calibration gap"
    assert texts == [], "a measured disparity must not be marked as not measured"


def test_the_top_level_dashboard_marks_a_disparity_over_one_group_as_not_measured():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    y, p, _groups = _calibration_world()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = vfairness.create_calibration_dashboard(y, p, np.array(["a"] * len(y)))
    heights, texts = _summary_panel(fig)
    assert heights[0] == pytest.approx(_ece(y, p), abs=1e-9)
    # The NaN bar draws nothing, exactly like a measured 0.0, so the mark is the
    # only thing on the canvas telling the two apart.
    assert np.isnan(heights[1])
    assert texts == ["not measured"]


def test_the_top_level_dashboard_forwards_the_calibrated_scores_by_keyword():
    """calibrated_probs is the keyword a caller passes by name. A wrapper that
    dropped keywords would still draw a dashboard, with the 'after' half gone."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    y, p, groups = _calibration_world()
    calibrated = np.clip(np.where(groups == "b", p * 0.5, p), 0.0, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = vfairness.create_calibration_dashboard(y, p, groups, calibrated_probs=calibrated)
    heights, _texts = _summary_panel(fig)
    assert len(fig.axes) == 5
    # Bars are drawn before-pair first, then after-pair: [overall, disparity] x 2.
    assert heights[0] == pytest.approx(_ece(y, p), abs=1e-9)
    assert heights[2] == pytest.approx(_ece(y, calibrated), abs=1e-9)
