"""Pins for three top-level and explainability units graded SEMI-PROVEN.

``vfairness.status.SurfaceStatus`` and ``vfairness.status.UnknownCapabilityError``
are the library's own published-status API, where the defect this programme
audits for would be most embarrassing: a share of 0.0 for a state nobody
counted, or a misspelled name answered with a status. ``LinearShapExplainer.
explain_global`` maps ``explain_local`` over the rows of a matrix. Each was
judged honest before without a pin sabotaged for that unit alone; nothing was
changed in the library for them on 2026-11-28.
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pytest

from vfairness.status import CapabilityStatus, SurfaceStatus, UnknownCapabilityError

# `vfairness.status` is also the name of the function the package re-exports, so
# `from vfairness import status` hands back the function, not the module.
status_module = importlib.import_module("vfairness.status")

# ---------------------------------------------------------------------------
# SurfaceStatus
# ---------------------------------------------------------------------------


def test_surface_status_share_is_the_fraction_it_was_given():
    surface = SurfaceStatus(
        total=40,
        counts={"CHECKED": 29, "NOT CHECKED": 11},
        evidence_dates=(),
        library_version="test",
    )
    # Independently: 29 / 40 and 11 / 40, under any spelling of the state.
    assert surface.share("CHECKED") == pytest.approx(29 / 40)
    assert surface.share("checked") == pytest.approx(29 / 40)
    assert surface.share("not-checked") == pytest.approx(11 / 40)
    assert surface.share("not_checked") == pytest.approx(11 / 40)
    # A declared state with no members over a full tally is a measured zero.
    assert surface.share("FIX PENDING") == pytest.approx(0.0, abs=1e-12)


def test_surface_status_of_the_installed_ledger_accounts_for_every_unit():
    surface = status_module.status()
    assert isinstance(surface, SurfaceStatus)
    assert surface.total > 1000
    assert sum(surface.counts.values()) == surface.total
    shares = [surface.share(state) for state in ("CHECKED", "NOT CHECKED", "FIX PENDING")]
    assert sum(shares) == pytest.approx(1.0)


def test_surface_status_share_refuses_what_it_cannot_answer():
    """REFUSAL. SurfaceStatus.share for an empty surface, for an absent state
    over a tally that misses units, and for a state that does not exist: each
    raises, never the 0.0 that reads as "none of them"."""
    empty = SurfaceStatus(total=0, counts={}, evidence_dates=(), library_version="test")
    with pytest.raises(ValueError, match="no population"):
        empty.share("CHECKED")

    partial = SurfaceStatus(
        total=1567, counts={"CHECKED": 1307}, evidence_dates=(), library_version="test"
    )
    with pytest.raises(ValueError, match="260 are in no state"):
        partial.share("NOT CHECKED")
    # The state that WAS supplied still answers: dividing two given numbers
    # invents nothing.
    assert partial.share("CHECKED") == pytest.approx(1307 / 1567)

    with pytest.raises(ValueError, match="not a published status state"):
        partial.share("passed")


# ---------------------------------------------------------------------------
# UnknownCapabilityError
# ---------------------------------------------------------------------------


def test_a_published_name_resolves_to_a_status_not_to_unknown_capability_error():
    resolved = status_module.status("vfairness.status.SurfaceStatus")
    assert isinstance(resolved, CapabilityStatus)
    assert resolved.state in {"CHECKED", "NOT CHECKED", "FIX PENDING"}
    assert "vfairness.status.SurfaceStatus" in resolved.units
    assert status_module.status(SurfaceStatus).name == "vfairness.status.SurfaceStatus"


def test_unknown_capability_error_is_raised_for_a_name_that_is_not_published():
    """REFUSAL. A misspelled name raises UnknownCapabilityError (a LookupError,
    so an ordinary `except LookupError` catches it), never a NOT CHECKED status
    that would read as a finding about the library."""
    assert issubclass(UnknownCapabilityError, LookupError)
    with pytest.raises(UnknownCapabilityError, match="not on the public surface"):
        status_module.status("vfairness.no_such_capability_xyz")
    with pytest.raises(UnknownCapabilityError, match="cannot work out a capability name"):
        status_module.status(42)
    with pytest.raises(UnknownCapabilityError):
        status_module.require_checked("no_such_capability_xyz")


# ---------------------------------------------------------------------------
# LinearShapExplainer.explain_global
# ---------------------------------------------------------------------------

KW = dict(subject_id="p3-subject", model_hash="0" * 64, data_hash="1" * 64)


@pytest.fixture(scope="module")
def fitted():
    pytest.importorskip("shap")
    sklearn_linear = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(20261128)
    X = rng.normal(0, 1, (200, 3))
    y = (1.5 * X[:, 0] - 0.7 * X[:, 2] + rng.normal(0, 0.5, 200) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sklearn_linear.LogisticRegression(max_iter=500).fit(X, y)
    return model, X


def _explainer():
    from vfairness.xai.explainers.shap_adapter import LinearShapExplainer

    return LinearShapExplainer()


def test_explain_global_attributes_every_row_exactly(fitted):
    model, X = fitted
    background, rows = X[:100], X[100:106]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explanations = _explainer().explain_global(
            model, rows, background, feature_names=["a", "b", "c"], **KW
        )

    assert [e.instance_id for e in explanations] == [f"p3-subject#row-{i}" for i in range(6)]
    coef = model.coef_[0]
    mean = background.mean(axis=0)
    for row, explanation in zip(rows, explanations):
        # Independently: closed-form linear SHAP, coef_j * (x_j - E[x_j]).
        values = {a.feature: a.contribution for a in explanation.attributions}
        expected = dict(zip(["a", "b", "c"], coef * (row - mean)))
        assert values == pytest.approx(expected, abs=1e-6)
        assert explanation.prediction == pytest.approx(float(model.decision_function(row[None])[0]))
        assert explanation.params["local_accuracy_ok"] is True


def test_explain_global_of_no_rows_is_no_explanations(fitted):
    """REFUSAL in the only form it can take for a per-row list.
    LinearShapExplainer.explain_global on zero rows returns an EMPTY list,
    never one explanation of zeros that would read as "no feature mattered"."""
    model, X = fitted
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explanations = _explainer().explain_global(model, X[:0], X[:100], **KW)
    assert explanations == []


def test_explain_global_discloses_an_unattributable_background(fitted):
    """REFUSAL. explain_global over an empty background: every contribution is
    NaN, named unattributed, and local accuracy is unchecked (None), per row."""
    model, X = fitted
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explanations = _explainer().explain_global(
            model, X[:2], X[:0], feature_names=["a", "b", "c"], **KW
        )
    assert len(explanations) == 2
    for explanation in explanations:
        assert all(np.isnan(a.contribution) for a in explanation.attributions)
        assert explanation.params["unattributed_features"] == ["a", "b", "c"]
        assert explanation.params["local_accuracy_ok"] is None
