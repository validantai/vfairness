"""Pins for six experimentation units that were graded SEMI-PROVEN.

Each was run and judged honest before, but the pins covered its family rather
than the unit, and none had been sabotaged on its own. Every test below drives
the unit from its real producer (``FairnessExperiment``, ``ExperimentAnalysis``,
``FairnessPowerAnalyzer``) on healthy data with a difference worth finding, and
recomputes the expected value independently, then on the degenerate input where
the thing measured does not exist.

Two units were not honest when re-run on 2026-11-28 and were fixed:

* ``ExperimentResult.save`` wrote bare ``NaN`` tokens for every value an
  unmeasurable experiment could not compute, which no strict JSON parser reads.
* ``create_factorial_design`` overwrote a column the frame already held, and
  accepted a repeated factor name that collapses the cell index.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.operations.experimentation.analysis import (
    CausalDecomposition,
    ExperimentAnalysis,
    ExperimentRecommendation,
)
from vfairness.operations.experimentation.experiment import (
    ExperimentConfig,
    ExperimentResult,
    FairnessExperiment,
    create_factorial_design,
)
from vfairness.operations.experimentation.power import (
    FairnessPowerAnalyzer,
    PowerConfig,
    SequentialTestResult,
    SPRTDecision,
)

N_PER_ARM = 300


def _arm(rng: np.random.Generator, treated: bool, n: int = N_PER_ARM) -> pd.DataFrame:
    """Outcome moves through the mediator AND directly, so both paths exist."""
    t = 1.0 if treated else 0.0
    mediator = rng.normal(0.0, 1.0, n) + t
    outcome = 0.5 * mediator + 0.3 * t + rng.normal(0.0, 1.0, n)
    return pd.DataFrame(
        {
            "g": np.repeat(["a", "b"], n // 2),
            "y": outcome,
            "m": mediator,
            "m_missing": np.nan,
        }
    )


def _experiment(seed: int = 5, outcome_missing_in_treatment: bool = False):
    rng = np.random.default_rng(seed)
    control, treatment = _arm(rng, False), _arm(rng, True)
    if outcome_missing_in_treatment:
        treatment = treatment.assign(y=np.nan)
    experiment = FairnessExperiment(
        control, treatment, protected_attributes=["g"], outcome_column="y"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = experiment.run_full_analysis()
    return experiment, result, control, treatment


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# CausalDecomposition.to_dict
# ---------------------------------------------------------------------------


def test_causal_decomposition_to_dict_carries_the_measured_decomposition():
    """CausalDecomposition.to_dict on a real mediation: the total effect is the
    difference in arm means (OLS on a binary treatment), and the direct and
    indirect paths are recomputed here with numpy least squares."""
    experiment, result, control, treatment = _experiment()
    payload = _quiet(
        ExperimentAnalysis(result, experiment=experiment).mediation_analysis, "m"
    ).to_dict()

    treat = np.r_[np.zeros(len(control)), np.ones(len(treatment))]
    y = np.r_[control["y"], treatment["y"]]
    m = np.r_[control["m"], treatment["m"]]
    total = treatment["y"].mean() - control["y"].mean()
    coefs = np.linalg.lstsq(np.c_[np.ones_like(treat), treat, m], y, rcond=None)[0]
    a_path = np.polyfit(treat, m, 1)[0]

    assert payload["total_effect"] == pytest.approx(total, abs=1e-6)
    assert payload["direct_effect"] == pytest.approx(coefs[1], abs=1e-6)
    assert payload["indirect_effect"] == pytest.approx(a_path * coefs[2], abs=1e-6)
    assert payload["proportion_mediated"] == pytest.approx(abs(a_path * coefs[2] / total), abs=1e-4)
    assert 0.2 < payload["proportion_mediated"] < 0.9, "the fixture lost its mediation"
    assert all(v is True for v in payload["steps_satisfied"].values())


def test_causal_decomposition_to_dict_keeps_every_could_not_check():
    """REFUSAL. CausalDecomposition.to_dict of a mediator with no value at all:
    every effect stays NaN and every Baron & Kenny step stays None, never the
    0.0 / False that would read as a measured absence of mediation."""
    experiment, result, _c, _t = _experiment()
    payload = _quiet(
        ExperimentAnalysis(result, experiment=experiment).mediation_analysis, "m_missing"
    ).to_dict()

    for key in (
        "total_effect",
        "direct_effect",
        "indirect_effect",
        "proportion_mediated",
        "proportion_mediated_raw",
    ):
        # Null at the JSON boundary (package rule, 2026-11-29), key present.
        assert key in payload and payload[key] is None, f"{key} became {payload[key]!r}"
    assert payload["steps_satisfied"], "the step ledger was dropped"
    assert all(v is None for v in payload["steps_satisfied"].values()), payload


# ---------------------------------------------------------------------------
# ExperimentRecommendation.to_dict
# ---------------------------------------------------------------------------


def test_experiment_recommendation_to_dict_carries_the_measured_recommendation():
    experiment, result, _c, _t = _experiment()
    recommendation = _quiet(
        ExperimentAnalysis(result, experiment=experiment).decision_recommendation
    )
    payload = recommendation.to_dict()

    assert payload["decision"] == recommendation.decision.value
    assert payload["confidence"] == pytest.approx(recommendation.confidence, abs=5e-5)
    assert payload["reasoning"] == recommendation.reasoning
    assert payload["caveats"] == recommendation.caveats
    # Independently: the overall effect the reasoning quotes is the arm mean gap.
    assert f"{result.overall_effect:.4f}" in payload["reasoning"][0]
    json.dumps(payload)


def test_experiment_recommendation_to_dict_keeps_the_could_not_check_caveats():
    """REFUSAL. ExperimentRecommendation.to_dict of an experiment whose treatment
    arm has no outcome: the recommendation says nothing could be tested, and the
    serialised form must carry those caveats rather than a bare decision."""
    experiment, result, _c, _t = _experiment(outcome_missing_in_treatment=True)
    recommendation = _quiet(
        ExperimentAnalysis(result, experiment=experiment).decision_recommendation
    )
    payload = recommendation.to_dict()

    assert payload["decision"] != "deploy_treatment"
    assert any("COULD NOT BE TESTED" in r for r in payload["reasoning"]), payload["reasoning"]
    assert any("not as a negative result" in c for c in payload["caveats"]), payload["caveats"]
    assert payload["caveats"] == recommendation.caveats
    assert "heterogeneity" in payload["trade_offs"]


# ---------------------------------------------------------------------------
# ExperimentResult.save
# ---------------------------------------------------------------------------


def _strict_load(path) -> dict:
    """json.loads with the NaN/Infinity extension switched off, as a browser reads it."""

    def _refuse(token):
        raise ValueError(f"bare {token} token: not JSON")

    with open(path, encoding="utf-8") as handle:
        return json.loads(handle.read(), parse_constant=_refuse)


def test_experiment_result_save_writes_the_measured_effects(tmp_path):
    _e, result, control, treatment = _experiment()
    destination = tmp_path / "experiment.json"
    result.save(str(destination))
    saved = _strict_load(destination)

    assert saved["overall_effect"] == pytest.approx(
        treatment["y"].mean() - control["y"].mean(), abs=1e-6
    )
    assert saved["n_intersections"] == 2
    for effect in saved["intersection_effects"]:
        group = effect["intersection"][0]
        expected = (
            treatment.loc[treatment["g"] == group, "y"].mean()
            - control.loc[control["g"] == group, "y"].mean()
        )
        assert effect["effect"] == pytest.approx(expected, abs=1e-6)
    assert isinstance(saved["heterogeneity_detected"], bool)


def test_experiment_result_save_writes_null_not_a_bare_nan(tmp_path):
    """REFUSAL. ExperimentResult.save on an experiment where nothing could be
    compared. The file must parse strictly, and each value that was not
    computed must be null under its own key: not NaN (unparseable), not 0.0
    (a measured zero effect), and not missing (a different thing from null)."""
    _e, result, _c, _t = _experiment(outcome_missing_in_treatment=True)
    assert math.isnan(result.overall_effect), "anti-vacuity: the fixture measured something"

    destination = tmp_path / "experiment.json"
    result.save(str(destination))
    text = destination.read_text(encoding="utf-8")
    assert "NaN" not in text, [ln for ln in text.splitlines() if "NaN" in ln][:5]
    saved = _strict_load(destination)

    assert saved["overall_effect"] is None
    assert saved["overall_p_value"] is None
    assert saved["heterogeneity_detected"] is None
    assert saved["power_results"] and all(v is None for v in saved["power_results"].values())
    assert saved["n_excluded"] == 2
    # The in-process surface keeps the float NaN its consumers test with isfinite.
    assert result.to_dict()["overall_effect"] is None  # null at the JSON boundary


def test_experiment_result_save_keeps_a_measured_zero():
    """OVER-CORRECTION CONTROL: only non-finite numbers become null."""
    result = ExperimentResult(
        overall_effect=0.0,
        overall_ci=(-0.1, 0.1),
        overall_p_value=1.0,
        intersection_effects=[],
        heterogeneity_detected=False,
        heterogeneity_p_value=0.42,
    )
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        destination = Path(folder) / "zero.json"
        result.save(str(destination))
        saved = _strict_load(destination)
    assert saved["overall_effect"] == pytest.approx(0.0, abs=1e-12)
    assert saved["overall_ci"] == pytest.approx([-0.1, 0.1])
    assert saved["heterogeneity_detected"] is False


# ---------------------------------------------------------------------------
# create_factorial_design
# ---------------------------------------------------------------------------


def test_create_factorial_design_encodes_every_cell_of_the_design():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"g": rng.choice(["a", "b"], 4000), "x": rng.random(4000)})
    out = create_factorial_design(frame, ["f1", "f2", "f3"], random_state=11)

    # The input is untouched and every original column survives as it was.
    pd.testing.assert_frame_equal(out[["g", "x"]], frame)
    for factor in ("f1", "f2", "f3"):
        assert set(out[factor].unique()) == {0, 1}
    # Independently: the cell index is the binary number f1 + 2 f2 + 4 f3.
    expected = out["f1"] + 2 * out["f2"] + 4 * out["f3"]
    assert (out["treatment_cell"] == expected).all()
    counts = out["treatment_cell"].value_counts()
    assert sorted(counts.index) == list(range(8)), "a cell of the 2^3 design never occurs"
    assert counts.min() > 4000 / 8 * 0.8, counts.to_dict()


def test_create_factorial_design_refuses_to_overwrite_a_column():
    """REFUSAL. create_factorial_design with a factor named like an existing
    column used to replace that column (here the group labels) with the random
    draw and return it under the same name."""
    frame = pd.DataFrame({"g": ["a", "b"] * 10, "x": range(20)})
    with pytest.raises(ValueError, match=r"\['g'\] already exist"):
        create_factorial_design(frame, ["g"], random_state=1)
    with pytest.raises(ValueError, match="treatment_cell"):
        create_factorial_design(frame.assign(treatment_cell=1), ["f"], random_state=1)
    assert frame["g"].tolist() == ["a", "b"] * 10


def test_create_factorial_design_refuses_a_repeated_factor():
    """REFUSAL. ["f", "f"] used to encode only cells 0 and 3 of a 2^2 design."""
    frame = pd.DataFrame({"x": range(20)})
    with pytest.raises(ValueError, match=r"\['f'\] appear more than once"):
        create_factorial_design(frame, ["f", "f"], random_state=1)


# ---------------------------------------------------------------------------
# PowerResult.to_dict and SequentialTestResult.to_dict
# ---------------------------------------------------------------------------


def _power_experiment(n_small: int = 12):
    """Group a has 150 per arm and a real 0.4 sd effect; group b only n_small."""
    rng = np.random.default_rng(21)

    def arm(shift, n_a, n_b):
        return pd.DataFrame(
            {
                "g": ["a"] * n_a + ["b"] * n_b,
                "y": np.r_[rng.normal(shift, 1.0, n_a), rng.normal(shift, 1.0, n_b)],
            }
        )

    return FairnessExperiment(
        arm(0.0, 150, n_small),
        arm(0.4, 150, n_small),
        protected_attributes=["g"],
        outcome_column="y",
        config=ExperimentConfig(min_group_size=5),
    )


def test_power_result_to_dict_carries_the_measured_power():
    analyzer = FairnessPowerAnalyzer(_power_experiment(), PowerConfig(min_group_size=30))
    rows = {tuple(r.intersection): r.to_dict() for r in _quiet(analyzer.get_detailed_results, 0.3)}

    measured = rows[("a",)]
    # Independently: Phi(d * sqrt(n / 2) - z_{alpha/2}) at the 150 rows per arm.
    expected = stats.norm.cdf(0.3 * math.sqrt(150 / 2) - stats.norm.ppf(1 - 0.05 / 2))
    assert measured["power"] == pytest.approx(expected, abs=1e-4)
    assert measured["is_powered"] is bool(expected >= 0.8)
    assert measured["n_control"] == measured["n_treatment"] == 150
    assert measured["effect_size"] == pytest.approx(0.3)


def test_power_result_to_dict_keeps_power_that_was_not_computed():
    """REFUSAL. PowerResult.to_dict for an intersection below the size floor:
    power NaN and is_powered None, never 0.0 / False ("underpowered")."""
    analyzer = FairnessPowerAnalyzer(_power_experiment(), PowerConfig(min_group_size=30))
    rows = {tuple(r.intersection): r.to_dict() for r in _quiet(analyzer.get_detailed_results, 0.3)}

    refused = rows[("b",)]
    assert "power" in refused and refused["power"] is None, refused
    assert refused["is_powered"] is None
    # The counts ARE measured and must not be blanked with the power.
    assert refused["n_control"] == refused["n_rows_control"] == 12


def test_sequential_test_result_to_dict_carries_the_measured_ratio():
    analyzer = FairnessPowerAnalyzer(_power_experiment(), PowerConfig(min_group_size=30))
    results = _quiet(analyzer.sequential_test, 0.3)
    payload = results[("a",)].to_dict()

    alpha, beta = 0.05, 1 - 0.8
    assert payload["upper_boundary"] == pytest.approx(math.log((1 - beta) / alpha), abs=1e-4)
    assert payload["lower_boundary"] == pytest.approx(math.log(beta / (1 - alpha)), abs=1e-4)
    assert payload["log_likelihood_ratio"] == pytest.approx(
        results[("a",)].log_likelihood_ratio, abs=5e-5
    )
    assert math.isfinite(payload["log_likelihood_ratio"])
    assert payload["decision"] in {"reject_null", "accept_null", "continue"}
    assert payload["n_observations"] == 300


def test_sequential_test_result_to_dict_keeps_a_test_that_never_ran():
    """REFUSAL. SequentialTestResult.to_dict for an arm with no observation:
    decision could_not_check and a NaN ratio, never 0.0 (the midpoint of the
    Wald boundaries, which reads as balanced evidence)."""
    experiment = _power_experiment()
    experiment.treatment.loc[experiment.treatment["g"] == "b", "y"] = np.nan
    analyzer = FairnessPowerAnalyzer(experiment, PowerConfig(min_group_size=5))
    payload = _quiet(analyzer.sequential_test, 0.3)[("b",)].to_dict()

    assert payload["decision"] == SPRTDecision.COULD_NOT_CHECK.value
    assert "log_likelihood_ratio" in payload and payload["log_likelihood_ratio"] is None, payload
    assert payload["stopped_early"] is False
    assert math.isfinite(payload["upper_boundary"]) and math.isfinite(payload["lower_boundary"])


def test_sequential_test_result_to_dict_never_rounds_a_nan_into_a_number():
    payload = SequentialTestResult(
        ("f",), SPRTDecision.COULD_NOT_CHECK, float("nan"), 2.7726, -1.5581, False
    ).to_dict()
    assert payload["log_likelihood_ratio"] is None
    assert payload["upper_boundary"] == pytest.approx(2.7726)


def test_the_decomposition_class_is_the_one_under_test():
    """Anti-vacuity for the to_dict pins: the producer returns this class."""
    experiment, result, _c, _t = _experiment()
    decomposition = _quiet(
        ExperimentAnalysis(result, experiment=experiment).mediation_analysis, "m"
    )
    assert isinstance(decomposition, CausalDecomposition)
    recommendation = _quiet(
        ExperimentAnalysis(result, experiment=experiment).decision_recommendation
    )
    assert isinstance(recommendation, ExperimentRecommendation)
