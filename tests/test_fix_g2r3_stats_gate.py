"""G2-R3 fix: the log-ratio parity rule and the gate's margins read from the baseline.

1. ``parity_value`` recognises a log ratio by a positive whole-token rule (log, ln,
   logarithm, logarithmic, an optional base 2, 10 or e, an optional odds, risk,
   rate or ratio written onto it), measured on a labelled set in both directions;
   ``explain_confidence_interval`` reads those intervals against 0.
2. ``ModelFairnessGate``: a margin no result can meet FROM THE GIVEN BASELINE is
   could-not-check at both entry points and every hierarchical level, and a
   breached degradation margin no longer overwrites an unusable improvement
   margin's COULD NOT CHECK: both are said, separately.

Expected values are written out by hand from the definitions, never read back
from the function under test.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

# ===========================================================================
# 1. Parity value of a log ratio, on a labelled set
# ===========================================================================

#: (name, the value the metric takes at parity, or None when it has none).
#: The first 33 are the G2-R3 examiner's set, the rest added here.
LABELLED = [
    # differences, parity 0
    ("average_odds_difference", 0.0),
    ("calibration_error_gap", 0.0),
    ("brier_score_difference", 0.0),
    ("log_loss_difference", 0.0),
    ("fnr_disparity", 0.0),
    ("selection_rate_gap_with_ci", 0.0),
    ("Equalized Odds Difference", 0.0),
    ("mean_prediction_difference", 0.0),
    ("ndcg_parity", 0.0),
    # ratios, parity 1
    ("equalized_odds_ratio", 1.0),
    ("false_positive_rate_ratio", 1.0),
    ("Adverse Impact Ratio", 1.0),
    ("selection-rate-ratio", 1.0),
    ("odds_ratio", 1.0),
    ("risk_ratio_with_ci", 1.0),
    # log ratios, parity 0
    ("log_risk_ratio_with_ci", 0.0),
    ("log2_selection_rate_ratio", 0.0),
    ("log10_odds_ratio", 0.0),
    ("ln_risk_ratio", 0.0),
    ("logarithmic_disparate_impact_ratio", 0.0),
    ("logodds_ratio", 0.0),
    # model errors and floors: no parity value
    ("mean_squared_error", None),
    ("root_mean_squared_error", None),
    ("log_loss", None),
    ("cross_entropy_loss", None),
    ("max_calibration_error", None),
    ("worst_group_accuracy", None),
    ("brier_score", None),
    ("hinge_loss", None),
    ("classification_error", None),
    # names the registry cannot place
    ("kl_divergence", None),
    ("theil_index", None),
    ("ratio", None),
    # added: more log spellings, parity 0
    ("LOG10 Odds Ratio", 0.0),
    ("Ln-Risk-Ratio", 0.0),
    ("loge_risk_ratio", 0.0),
    ("log_e_odds_ratio", 0.0),
    ("logarithm_odds_ratio", 0.0),
    ("lnodds_ratio", 0.0),
    ("log10odds_ratio", 0.0),
    ("logrisk_ratio", 0.0),
    ("selection_rate_log_ratio", 0.0),
    ("log_odds_ratio_with_ci", 0.0),
    ("log_likelihood_ratio", 0.0),
    ("log2_disparate_impact_ratio_with_ci", 0.0),
    # added: words that begin with "log" or hold it, and are not a logarithm
    ("logistic_regression_odds_ratio", 1.0),
    ("login_rate_ratio", 1.0),
    ("catalog_selection_ratio", 1.0),
    ("dialog_completion_rate_ratio", 1.0),
    ("blog_click_ratio", 1.0),
    # A loss is a violation token, so a ratio of losses is a contradictory name the
    # registry declines (metric_direction UNKNOWN), log or not.
    ("log_loss_ratio", None),
    ("logit_ratio", 1.0),
    ("long_odds_ratio", 1.0),
    # added: a log name that is a difference stays a difference
    ("log_odds_difference", 0.0),
    ("ln_risk_gap", 0.0),
]


def test_the_labelled_set_is_read_without_an_error_in_either_direction():
    from vfairness.evaluation.vfairness_metrics._metric_direction import parity_value

    fabricated, over_refused = [], []
    for name, expected in LABELLED:
        got = parity_value(name)
        if expected is None and got is not None:
            fabricated.append((name, got))
        elif expected is not None and got is None:
            over_refused.append(name)
        elif expected is not None and got != pytest.approx(expected):
            fabricated.append((name, got))
    assert len(LABELLED) >= 40
    assert fabricated == [] and over_refused == []


@pytest.mark.parametrize(
    "name",
    [
        "log10_odds_ratio",
        "ln_risk_ratio",
        "log2_selection_rate_ratio",
        "logarithmic_disparate_impact_ratio",
        "logodds_ratio",
    ],
)
def test_a_log_ratio_interval_is_read_against_zero(name):
    """FairExplAIner().explain_confidence_interval('log10_odds_ratio', 0.02,
    -0.08, 0.12) read 'excludes parity (1) ... statistically significant'."""
    from vfairness.evaluation.vfairness_metrics.explainer import FairExplAIner

    card = FairExplAIner().explain_confidence_interval(name, 0.02, -0.08, 0.12)
    assert "includes parity (0)" in card.evaluation
    assert "statistically significant" not in card.evaluation.replace(
        "may not be statistically significant", ""
    )
    # The same name with an interval that excludes 0 is a finding.
    card = FairExplAIner().explain_confidence_interval(name, 0.3, 0.2, 0.4)
    assert "excludes parity (0)" in card.evaluation


@pytest.mark.parametrize(
    "name", ["odds_ratio", "login_rate_ratio", "logistic_regression_odds_ratio"]
)
def test_control_a_plain_ratio_interval_is_still_read_against_one(name):
    from vfairness.evaluation.vfairness_metrics.explainer import FairExplAIner

    card = FairExplAIner().explain_confidence_interval(name, 1.02, 0.92, 1.12)
    assert "includes parity (1)" in card.evaluation
    card = FairExplAIner().explain_confidence_interval(name, 0.02, -0.08, 0.12)
    assert "excludes parity (1)" in card.evaluation


# ===========================================================================
# 2. The gate's margins, from the given baseline
# ===========================================================================

DPD = "demographic_parity_difference"
DIR = "disparate_impact_ratio"


def _gate(metric, threshold, **cfg):
    from vfairness.operations.cicd.gate import GateConfig, ModelFairnessGate

    return ModelFairnessGate(
        config=GateConfig(metrics=[metric], thresholds={metric: threshold}, **cfg)
    )


def _iv(value, half=0.01):
    from vfairness.operations.cicd.gate import MetricInterval

    return MetricInterval(
        lower_90=max(0.0, value - half),
        upper_90=min(1.0, value + half),
        lower_95=max(0.0, value - 1.5 * half),
        upper_95=min(1.0, value + 1.5 * half),
        method="given",
    )


def _rows_at(rate_b, n=4000):
    """Predictions where group a is selected at 0.5 and b at ``rate_b``."""
    k = int(round(rate_b * n))
    y = np.r_[np.tile([0, 1], n // 2), np.r_[np.ones(k), np.zeros(n - k)]].astype(int)
    g = np.array(["a"] * n + ["b"] * n)
    return y, y.copy(), g


def _decide(entry, metric, threshold, value, baseline, **cfg):
    gate = _gate(metric, threshold, **cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if entry == "evaluate":
            # Equal rates in both groups: dpd 0.0 and DIR 1.0, the best values.
            assert value in (0.0, 1.0)
            d = gate.evaluate(*_rows_at(0.5), baseline_metrics={metric: baseline})
        else:
            d = gate.evaluate_from_metrics(
                {metric: value}, baseline_metrics={metric: baseline}, intervals={metric: _iv(value)}
            )
    (row,) = d.metric_evaluations
    json.dumps(d.to_dict(), allow_nan=False)
    return d, row


ENTRIES = ["evaluate", "evaluate_from_metrics"]

#: (metric, threshold, best value, baseline, config, requirement words). In each,
#: the baseline leaves less room than the margin asks for, so every model fails.
UNREACHABLE = [
    (
        DIR,
        0.8,
        1.0,
        0.98,
        {"require_improvement": True, "improvement_margin": 0.05},
        "required improvement",
    ),
    (
        DPD,
        0.1,
        0.0,
        0.5,
        {"require_improvement": True, "improvement_margin": 0.6},
        "required improvement",
    ),
    (
        DPD,
        0.1,
        0.0,
        0.02,
        {"require_improvement": True, "improvement_margin": 0.05},
        "required improvement",
    ),
    (DPD, 0.1, 0.0, 0.3, {"allow_degradation_margin": -0.4}, "allowed degradation"),
    (DPD, 0.1, 0.0, 0.5, {"allow_degradation_margin": -0.6}, "allowed degradation"),
]


@pytest.mark.parametrize("metric, thr, best, base, cfg, words", UNREACHABLE)
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_margin_the_baseline_leaves_no_room_for_is_could_not_check(
    entry, metric, thr, best, base, cfg, words
):
    """The best model there is (DIR 1.0, dpd 0.0) against a 0.98 DIR baseline and a
    required improvement of 0.05 read BLOCKED 'did not improve by required margin'."""
    d, row = _decide(entry, metric, thr, best, base, **cfg)
    assert d.approved is False
    assert row.verdict == "could_not_check"
    assert row.message.startswith(f"COULD NOT CHECK the {words} for {metric}")
    assert f"from a baseline of {base:.4f}" in row.message
    assert "did not improve" not in row.message and "degraded beyond" not in row.message
    assert any(r.startswith("COULD NOT CHECK") for r in d.blocking_reasons)


@pytest.mark.parametrize(
    "metric, thr, value, base, cfg, approved",
    [
        # Reachable and met.
        (DIR, 0.8, 1.0, 0.8, {"require_improvement": True, "improvement_margin": 0.05}, True),
        (DPD, 0.1, 0.0, 0.5, {"require_improvement": True, "improvement_margin": 0.4}, True),
        # Exactly the most the baseline allows: met by the best value.
        (DPD, 0.1, 0.0, 0.5, {"require_improvement": True, "improvement_margin": 0.5}, True),
        # 1 - 0.75 is exactly 0.25: the most this baseline allows, met.
        (DIR, 0.8, 1.0, 0.75, {"require_improvement": True, "improvement_margin": 0.25}, True),
        (DPD, 0.1, 0.0, 0.5, {"allow_degradation_margin": -0.4}, True),
        (DPD, 0.1, 0.0, 0.3, {"allow_degradation_margin": -0.3}, True),
    ],
)
@pytest.mark.parametrize("entry", ENTRIES)
def test_control_a_margin_the_baseline_leaves_room_for_is_measured(
    entry, metric, thr, value, base, cfg, approved
):
    d, row = _decide(entry, metric, thr, value, base, **cfg)
    assert d.approved is approved and row.verdict == "within", row.message


@pytest.mark.parametrize(
    "metric, thr, value, base, cfg, words",
    [
        (
            DIR,
            0.8,
            0.82,
            0.8,
            {"require_improvement": True, "improvement_margin": 0.05},
            "did not improve by required margin",
        ),
        (
            DPD,
            0.3,
            0.2,
            0.5,
            {"require_improvement": True, "improvement_margin": 0.4},
            "did not improve by required margin",
        ),
        (DPD, 0.3, 0.2, 0.5, {"allow_degradation_margin": -0.4}, "degraded beyond allowed margin"),
    ],
)
def test_control_a_reachable_margin_that_is_missed_still_blocks_by_measurement(
    metric, thr, value, base, cfg, words
):
    d, row = _decide("evaluate_from_metrics", metric, thr, value, base, **cfg)
    assert d.approved is False
    assert row.verdict != "could_not_check" and row.message == f"{metric} {words}"


def test_the_reachability_rule_makes_no_claim_it_cannot_support():
    from vfairness.evaluation.vfairness_metrics._metric_direction import (
        BoundRole,
        _unreachable_margin_reason,
    )

    imp = BoundRole.REQUIRED_IMPROVEMENT
    # No declared range, no direction, an unmeasurable baseline or bound, a
    # baseline outside the range, the threshold role: no claim.
    assert _unreachable_margin_reason("net_benefit_parity", 5.0, imp, 0.5) is None
    assert _unreachable_margin_reason("kl_divergence", 5.0, imp, 0.5) is None
    assert _unreachable_margin_reason(DPD, 0.6, imp, float("nan")) is None
    assert _unreachable_margin_reason(DPD, 0.6, imp, None) is None
    assert _unreachable_margin_reason(DPD, float("nan"), imp, 0.5) is None
    assert _unreachable_margin_reason(DPD, 0.6, imp, 1.5) is None
    assert _unreachable_margin_reason(DPD, 0.6, BoundRole.THRESHOLD, 0.5) is None
    # The pole every result meets never fabricates a fail, so it is left alone.
    assert _unreachable_margin_reason(DPD, -0.9, imp, 0.5) is None
    assert _unreachable_margin_reason(DPD, 0.9, BoundRole.ALLOWED_DEGRADATION, 0.5) is None
    # The improvement a lower-is-better metric can make is its baseline's magnitude.
    assert "is 0.3000" in _unreachable_margin_reason(DPD, 0.31, imp, 0.3)
    assert _unreachable_margin_reason(DPD, 0.3, imp, 0.3) is None
    # And a higher-is-better metric's is the distance to the top of its range.
    assert "is 0.0200" in _unreachable_margin_reason(DIR, 0.05, imp, 0.98)
    assert _unreachable_margin_reason(DIR, 0.02, imp, 0.98) is None
    # 1 - 0.9 is 0.09999999999999998 in floats: a margin of 0.1 is not refused.
    assert _unreachable_margin_reason(DIR, 0.1, imp, 0.9) is None


def test_every_hierarchical_level_reads_a_margin_out_of_reach_as_could_not_check():
    from vfairness.operations.cicd.gate import HierarchicalGateConfig

    n = 300
    a = np.array(["female"] * (2 * n) + ["male"] * (2 * n), dtype=object)
    b = np.array((["black"] * n + ["white"] * n) * 2, dtype=object)
    y = np.tile([0, 1], 2 * n)
    gate = _gate(DPD, 0.1, require_improvement=True, improvement_margin=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = gate.evaluate_hierarchical(
            y,
            y,
            {"a": a, "b": b},
            baseline_metrics={DPD: 0.02},
            hierarchical_config=HierarchicalGateConfig(),
        )
    rows = [e for level in d.level_results.values() for e in level.metric_evaluations]
    assert d.approved is False and len(rows) >= 3
    assert all(e.verdict == "could_not_check" for e in rows)
    assert not any("did not improve" in e.message for e in rows)


# ---------------------------------------------------------------------------
# Mixed margins: an unusable improvement margin beside a usable degradation one
# ---------------------------------------------------------------------------


def _mixed(entry, value, baseline=0.1):
    gate = _gate(
        DPD, 0.6, require_improvement=True, improvement_margin=5.0, allow_degradation_margin=0.1
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if entry == "evaluate":
            d = gate.evaluate(*_rows_at(0.5 + value), baseline_metrics={DPD: baseline})
        else:
            d = gate.evaluate_from_metrics(
                {DPD: value}, baseline_metrics={DPD: baseline}, intervals={DPD: _iv(value)}
            )
    (row,) = d.metric_evaluations
    return d, row


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_breached_degradation_margin_does_not_erase_an_unusable_improvement_margin(entry):
    """Improvement margin 5.0 (no rate gap can improve by it) and a degradation
    margin of 0.1, breached by 0.1 -> 0.5: it read verdict could_not_check with the
    message 'degraded beyond allowed margin', and COULD NOT CHECK was nowhere."""
    d, row = _mixed(entry, 0.5)
    payload = d.to_dict()
    json.dumps(payload, allow_nan=False)
    assert d.approved is False and row.verdict == "could_not_check"
    assert row.message.startswith(f"COULD NOT CHECK the required improvement for {DPD}")
    assert "required improvement of 5.0000" in row.message
    # The degradation check was measured, blocks on its own, and says so separately.
    assert f"SEPARATELY MEASURED: {DPD} degraded beyond allowed margin" in row.message
    assert "a degradation of 0.4000 against an allowed 0.1000" in row.message
    (reason,) = d.blocking_reasons
    assert reason.startswith("COULD NOT CHECK") and "SEPARATELY MEASURED" in reason
    row_dict = payload["metric_evaluations"][0]
    assert (
        row_dict["message"].startswith("COULD NOT CHECK")
        and "degraded beyond" in row_dict["message"]
    )


@pytest.mark.parametrize("entry", ENTRIES)
def test_control_a_degradation_inside_its_margin_adds_nothing(entry):
    d, row = _mixed(entry, 0.15)
    assert d.approved is False and row.verdict == "could_not_check"
    assert row.message.startswith("COULD NOT CHECK the required improvement")
    assert "degraded" not in row.message and "SEPARATELY" not in row.message


@pytest.mark.parametrize("entry", ENTRIES)
def test_control_a_degradation_on_a_passing_row_still_reads_as_before(entry):
    gate = _gate(DPD, 0.6, allow_degradation_margin=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if entry == "evaluate":
            d = gate.evaluate(*_rows_at(1.0), baseline_metrics={DPD: 0.1})
        else:
            d = gate.evaluate_from_metrics(
                {DPD: 0.5}, baseline_metrics={DPD: 0.1}, intervals={DPD: _iv(0.5)}
            )
    (row,) = d.metric_evaluations
    assert d.approved is False and row.message == f"{DPD} degraded beyond allowed margin"
