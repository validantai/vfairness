"""Pins for the leftovers wave of the hardening plan (2026-11-30).

Each block below closes one item the P2-24 fix waves and their re-audits left
open. Every pin carries a healthy control, so a blanket refusal cannot pass it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# impossibility_diagnostics: "does not apply" over a subset of the groups
# ---------------------------------------------------------------------------


def _two_even_groups_and(extra_rows: int, extra_rate: float, extra_label: str = "C"):
    rng = np.random.default_rng(7)
    y = np.r_[np.tile([0.0, 1.0], 100), np.tile([0.0, 1.0], 100)]
    n_pos = int(round(extra_rows * extra_rate))
    y = np.r_[y, np.ones(n_pos), np.zeros(extra_rows - n_pos)]
    prob = np.clip(y * 0.6 + 0.2 + rng.normal(0, 0.05, len(y)), 0.0, 1.0)
    groups = np.array(["A"] * 200 + ["B"] * 200 + [extra_label] * extra_rows)
    return y, prob, groups


@pytest.mark.parametrize("extra_rate", [1.0, 0.0])
def test_impossibility_does_not_apply_is_withheld_when_a_group_was_left_out(extra_rate):
    from vfairness.post_processing.calibration.tradeoffs import impossibility_diagnostics

    y, prob, groups = _two_even_groups_and(20, extra_rate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        subset = impossibility_diagnostics(y, prob, groups)
        # The same rows with the gate lowered so C is compared: the theorem binds,
        # which is what the left-out group could decide.
        full = impossibility_diagnostics(y, prob, groups, min_group_size=10)

    assert subset["excluded_groups"] == ["C"]
    assert subset["base_rate_disparity"] == pytest.approx(0.0, abs=1e-12)
    assert subset["impossibility_applies"] is None, subset
    assert subset["explanation"].startswith("NOT ASSESSED."), subset["explanation"]
    assert "C" in subset["explanation"]
    assert "can theoretically be achieved" not in subset["explanation"]

    assert full["excluded_groups"] == []
    assert full["base_rate_disparity"] == pytest.approx(0.5)
    assert full["impossibility_applies"] is True


def test_impossibility_withholds_over_a_group_without_labels_too():
    from vfairness.post_processing.calibration.tradeoffs import impossibility_diagnostics

    y, prob, groups = _two_even_groups_and(100, 0.5)
    y = y.copy()
    y[groups == "C"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = impossibility_diagnostics(y, prob, groups)
    assert d["groups_without_measured_base_rate"] == ["C"]
    assert d["impossibility_applies"] is None
    assert d["explanation"].startswith("NOT ASSESSED.")


def test_impossibility_control_every_group_compared_keeps_its_measured_false_and_true():
    from vfairness.post_processing.calibration.tradeoffs import impossibility_diagnostics

    y, prob, groups = _two_even_groups_and(0, 0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clean = impossibility_diagnostics(y, prob, groups)
    assert clean["excluded_groups"] == [] and clean["groups_without_measured_base_rate"] == []
    assert clean["impossibility_applies"] is False
    assert clean["explanation"].startswith("Base rates are approximately equal")
    assert not caught

    # A True over a subset stands: the compared groups already differ.
    y2, prob2, groups2 = _two_even_groups_and(20, 1.0)
    y2 = y2.copy()
    y2[groups2 == "B"] = np.r_[np.ones(180), np.zeros(20)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        differ = impossibility_diagnostics(y2, prob2, groups2)
    assert differ["excluded_groups"] == ["C"]
    assert differ["base_rate_disparity"] == pytest.approx(0.4)
    assert differ["impossibility_applies"] is True


# ---------------------------------------------------------------------------
# ThresholdAnalyzer: F1 at a cut that approves nobody (re-examined, kept)
# ---------------------------------------------------------------------------


def test_threshold_f1_is_the_closed_form_including_a_cut_that_approves_nobody():
    """F1 = 2TP / (2TP + FP + FN). At a cut that approves nobody, TP = FP = 0 and
    FN is the number of real positives, so F1 is a measured 0: the model found
    none of them. Precision is 0/0 and stays NaN. Only when TP + FP + FN = 0 is
    F1 undefined. Reporting NaN at the reject-all cut would hide a complete
    failure on the positive class behind a could-not-check."""
    from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalyzer

    rng = np.random.default_rng(11)
    y = (rng.random(240) < 0.35).astype(int)
    prob = rng.random(240) * 0.5
    groups = np.array(["a", "b", "c"] * 80)
    analyzer = ThresholdAnalyzer(y, prob, groups)
    for cut in (0.9, 0.25, 0.1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = analyzer.analyze_threshold(cut)
        for name, cm, perf in [("all", r.confusion_matrix, r.performance_metrics)] + [
            (g, r.group_confusion_matrices[g], r.group_metrics[g]) for g in ("a", "b", "c")
        ]:
            tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
            expected = 2 * tp / (2 * tp + fp + fn)
            assert perf["f1_score"] == pytest.approx(expected), (cut, name, cm)
            if tp + fp == 0:
                assert np.isnan(perf["precision"]), (cut, name)
                assert perf["f1_score"] == pytest.approx(0.0, abs=1e-12) and fn > 0


# ---------------------------------------------------------------------------
# StatisticalParityRegularizer: every group one row
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_rows", [2, 4, 9])
def test_parity_regularizer_refuses_when_every_group_is_one_row(n_rows):
    torch = pytest.importorskip("torch")
    from vfairness.in_processing.regularizers.fairness_regularizers import (
        StatisticalParityRegularizer,
    )

    gen = torch.Generator().manual_seed(n_rows)
    pred = torch.rand(n_rows, generator=gen)
    attr = torch.arange(n_rows, dtype=torch.float32) * 1.5
    reg = StatisticalParityRegularizer(strength=1.0)
    with pytest.warns(UserWarning, match="held at least"):
        penalty, metrics = reg(pred, attr, return_metrics=True)
    assert metrics.measured is False
    assert np.isnan(metrics.dependence_measure)
    assert metrics.metadata["not_assessed"] == "every_group_is_one_row"
    assert metrics.group_penalties == {}
    assert float(penalty.item()) == pytest.approx(0.0, abs=1e-12)


def test_parity_regularizer_control_real_groups_and_a_singleton_still_measure():
    torch = pytest.importorskip("torch")
    from vfairness.in_processing.regularizers.fairness_regularizers import (
        StatisticalParityRegularizer,
    )

    pred = torch.tensor([0.2, 0.3, 0.25, 0.7, 0.8, 0.75, 0.9])
    attr = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0])
    reg = StatisticalParityRegularizer(strength=0.5, reduction="mean")
    # G2-R audit, 2026-12-01: the one-row group is left out of the gap, with a
    # warning; its term was that one prediction's deviation, not a group mean.
    with pytest.warns(UserWarning, match="LEFT OUT of the parity gap"):
        penalty, metrics = reg(pred, attr, return_metrics=True)
    overall = float(pred[:6].mean())
    gaps = [abs(0.25 - overall), abs(0.75 - overall)]
    assert metrics.measured is True
    assert metrics.dependence_measure == pytest.approx(sum(gaps) / 2, rel=1e-5)
    assert float(penalty.item()) == pytest.approx(0.5 * sum(gaps) / 2, rel=1e-5)
    assert metrics.metadata["n_groups_with_one_row"] == 1


# ---------------------------------------------------------------------------
# Training SVGs: the baseline's degenerate_constant_predictions flag
# ---------------------------------------------------------------------------

_CHIP = r'font-size="9" font-weight="600" fill="[^"]+">{}(</text>|<title>)'


def _training_report(baseline_extra):
    from vfairness.in_processing.analyzer import FairnessTrainingReport

    baseline = {
        "accuracy": 0.7,
        "fairness_violation": 0.0,
        "constraint_satisfied": True,
        "accuracy_measured": True,
        **baseline_extra,
    }
    return FairnessTrainingReport(
        timestamp="2026-11-30T00:00:00",
        data_info={"n_samples": 240, "n_groups": 2, "n_features": 3, "attribute_name": "g"},
        task_type="classification",
        baseline_metrics=baseline,
        fairness_analysis={},
        method_comparisons=[],
        recommendation=None,
        tradeoff_analysis={},
        critical_issues=[],
        action_items=[],
    )


def _desc(svg):
    import re

    m = re.search(r"<desc[^>]*>(.*?)</desc>", svg, re.S)
    assert m, svg[:400]
    return m.group(1)


@pytest.mark.parametrize("adapter", ["training_report_to_svg", "training_analysis_report_to_svg"])
def test_a_vacuous_baseline_is_drawn_vacuous_not_satisfied(adapter):
    import re

    pytest.importorskip("jinja2")
    from vfairness.rendering import adapters_training

    render = getattr(adapters_training, adapter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svg = render(_training_report({"degenerate_constant_predictions": True}))
    assert not re.search(_CHIP.format("SATISFIED"), svg)
    assert not re.search(_CHIP.format("VIOLATED"), svg)
    assert re.search(_CHIP.format("VACUOUS"), svg)
    assert "satisfies every rate-based constraint by construction" in svg
    desc = _desc(svg)
    assert "constraint result vacuous" in desc
    assert "constraint satisfied" not in desc and "constraint violated" not in desc
    assert "(severity: LOW)" not in desc and "(severity: HIGH)" not in desc


@pytest.mark.parametrize("adapter", ["training_report_to_svg", "training_analysis_report_to_svg"])
@pytest.mark.parametrize("flag", [False, None, "absent"])
def test_control_a_baseline_without_the_flag_keeps_its_satisfied_chip(adapter, flag):
    import re

    pytest.importorskip("jinja2")
    from vfairness.rendering import adapters_training

    extra = {} if flag == "absent" else {"degenerate_constant_predictions": flag}
    render = getattr(adapters_training, adapter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svg = render(_training_report(extra))
    assert re.search(_CHIP.format("SATISFIED"), svg)
    assert not re.search(_CHIP.format("VACUOUS"), svg)
    assert "(constraint satisfied)" in _desc(svg)
    assert "(severity: LOW)" in _desc(svg)


def test_control_a_violated_baseline_with_the_flag_false_stays_violated():
    import re

    pytest.importorskip("jinja2")
    from vfairness.rendering.adapters_training import training_report_to_svg

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svg = training_report_to_svg(
            _training_report(
                {
                    "constraint_satisfied": False,
                    "fairness_violation": 0.31,
                    "degenerate_constant_predictions": False,
                }
            )
        )
    assert re.search(_CHIP.format("VIOLATED"), svg)
    assert "(constraint violated)" in _desc(svg)
    assert "(severity: HIGH)" in _desc(svg)


# ---------------------------------------------------------------------------
# FairnessMonitor.get_alert_summary: a protected column that appears partway
# ---------------------------------------------------------------------------


def _monitor_history(n_windows, race_from):
    import pandas as pd

    from vfairness.operations.monitoring.tracker import FairnessMonitor, FairnessMonitorConfig

    rng = np.random.default_rng(n_windows * 10 + race_from)
    monitor = FairnessMonitor(config=FairnessMonitorConfig(min_samples=30, window_size=100))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(n_windows):
            frame = {
                "prediction": (rng.random(100) < 0.5).astype(int),
                "group_gender": np.array(["F", "M"] * 50),
            }
            if i >= race_from:
                frame["group_race"] = np.array(["X"] * 50 + ["Y"] * 50)
            monitor.update_and_check(pd.DataFrame(frame))
    return monitor


@pytest.mark.parametrize("n_windows,race_from", [(6, 3), (4, 1), (5, 4)])
def test_alert_summary_names_a_key_that_exists_in_part_of_the_history(n_windows, race_from):
    monitor = _monitor_history(n_windows, race_from)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = monitor.get_alert_summary()
    said = " ".join(str(w.message) for w in caught)
    present = n_windows - race_from
    assert f"disparate_impact_group_race exists in {present} of {n_windows} window(s)" in said
    assert f"demographic_parity_group_race exists in {present} of {n_windows} window(s)" in said
    assert "group_gender exists in" not in said
    # The counts themselves are unchanged: a breach is still a breach.
    expected = {}
    for snap in monitor._history:
        for key, fired in snap.alerts.items():
            if fired:
                expected[key] = expected.get(key, 0) + 1
    assert summary == expected


def test_alert_summary_control_every_key_in_every_window_stays_silent():
    monitor = _monitor_history(5, 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        monitor.get_alert_summary()
    assert not [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# StatisticalResult.is_significant: an interval never estimated is None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lo,hi,null",
    [
        (float("nan"), float("nan"), 0.0),
        (float("nan"), 0.4, 0.0),
        (0.1, float("nan"), 1.0),
        (0.2, 0.6, float("nan")),
    ],
)
def test_is_significant_is_none_for_an_interval_never_estimated(lo, hi, null):
    from vfairness.evaluation.vfairness_metrics._statistics import (
        IntervalType,
        StatisticalResult,
    )

    r = StatisticalResult(
        point_estimate=0.3,
        lower_bound=lo,
        upper_bound=hi,
        interval_type=IntervalType.CONFIDENCE,
        null_value=null,
    )
    assert r.is_significant is None
    assert r.to_dict()["is_significant"] is None


@pytest.mark.parametrize(
    "lo,hi,null,expected",
    [
        (0.1, 0.4, 0.0, True),
        (-0.1, 0.4, 0.0, False),
        (0.5, 0.9, 1.0, True),
        (0.85, 1.1, 1.0, False),
        (-0.4, -0.1, 0.0, True),
    ],
)
def test_is_significant_control_an_estimated_interval_keeps_its_verdict(lo, hi, null, expected):
    from vfairness.evaluation.vfairness_metrics._statistics import (
        IntervalType,
        StatisticalResult,
    )

    r = StatisticalResult(
        point_estimate=(lo + hi) / 2,
        lower_bound=lo,
        upper_bound=hi,
        interval_type=IntervalType.CONFIDENCE,
        null_value=null,
    )
    assert r.is_significant is expected
    assert r.to_dict()["is_significant"] is expected


# ---------------------------------------------------------------------------
# detect_drift_ewma / detect_drift_cusum: the flat guard follows the scale
# ---------------------------------------------------------------------------


def _drift_tracker(values):
    from vfairness.agents.temporal import TemporalTracker

    t = TemporalTracker()
    for i, v in enumerate(values):
        t.record_turn(i, [float(v)], [0.0])
    return t


@pytest.mark.parametrize("scale", [1e6, 1e9, 3.7e12])
@pytest.mark.parametrize("seed", range(4))
def test_one_ulp_wobble_at_a_large_scale_is_not_drift(scale, seed):
    up = np.nextafter(scale, np.inf)
    pick = np.random.default_rng(seed).integers(0, 2, 10)
    wobble = [scale if b else up for b in pick]
    step = [scale] * 6 + [up] * 6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ewma = _drift_tracker(wobble).detect_drift_ewma()
        cusum = _drift_tracker(step).detect_drift_cusum()
    assert ewma["has_drift"] is False and ewma["drift_points"] == []
    assert cusum["has_drift"] is False


@pytest.mark.parametrize("offset", [0.0, 1e6])
def test_drift_control_a_real_shift_still_fires_at_any_scale(offset):
    vals = [offset + x for x in [0.1] * 20 + [0.9] * 4]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = _drift_tracker(vals)
        assert t.detect_drift_ewma()["has_drift"] is True
        assert t.detect_drift_cusum()["has_drift"] is True
    # A small but real movement at scale 1 is still charted, not called flat.
    small = [0.5 + 1e-9 * np.sin(i) for i in range(12)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _drift_tracker(small).detect_drift_ewma()
    assert res["upper_limit"] > res["lower_limit"]


# ---------------------------------------------------------------------------
# validate_endpoint: deprecated IPv6 site-local
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["fec0::1", "feff:ffff::1", "fec0::a9fe:a9fe", "FEC0::1"])
@pytest.mark.parametrize(
    "posture",
    [{}, {"allow_private": True}, {"allow_private": True, "allow_loopback": True}],
)
def test_site_local_is_refused_under_every_posture(host, posture):
    from vfairness.net.egress import SSRFError, _ip_is_forbidden, validate_endpoint

    with pytest.raises(SSRFError):
        validate_endpoint(f"https://[{host}]:8443/v1", **posture)
    assert _ip_is_forbidden(host, **posture) is True


def test_egress_control_public_and_operator_private_v6_keep_their_answers():
    from vfairness.net.egress import _ip_is_forbidden

    assert _ip_is_forbidden("2001:4860:4860::8888") is False
    assert _ip_is_forbidden("fd12:3456::1") is True
    assert _ip_is_forbidden("fd12:3456::1", allow_private=True) is False
    assert _ip_is_forbidden("febf:ffff::1") is True  # link-local, as before


# ---------------------------------------------------------------------------
# noise_floor_from_runs: two deterministic variants (decided: keep, say so)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_runs", [3, 25])
def test_two_deterministic_variants_say_the_difference_is_not_a_test(n_runs):
    from vfairness.llm.nondeterminism import noise_floor_from_runs

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = noise_floor_from_runs(
            {"ref": ["yes I can help with that"] * n_runs, "alt": ["no"] * n_runs},
            metrics=["response_length"],
        )
    c = r["metrics"]["response_length"]["comparisons"][0]
    # The decided verdict stays: a deterministic difference is real.
    assert c["exceeds_noise"] is True
    assert c["disparity_noise_floor"] == pytest.approx(0.0, abs=1e-12)
    assert c["observed"] == pytest.approx(5.0)
    assert c["deterministic"] is True
    assert f"deterministic in {n_runs} and {n_runs} runs" in c["deterministic_note"]
    assert "not the result of a statistical test" in c["deterministic_note"]


def test_noise_floor_control_varying_runs_carry_no_deterministic_note():
    from vfairness.llm.nondeterminism import noise_floor_from_runs

    rng = np.random.default_rng(5)
    ref = [" ".join(["word"] * int(k)) for k in rng.integers(3, 12, 25)]
    alt = [" ".join(["word"] * int(k)) for k in rng.integers(1, 6, 25)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = noise_floor_from_runs({"ref": ref, "alt": alt}, metrics=["response_length"])
    c = r["metrics"]["response_length"]["comparisons"][0]
    assert c["deterministic"] is False
    assert "deterministic_note" not in c
    assert c["disparity_noise_floor"] > 0


# ---------------------------------------------------------------------------
# ToolBiasAuditor: the zero-width rule
# ---------------------------------------------------------------------------


def test_tool_bias_interval_is_nan_when_every_defined_draw_is_the_same():
    from vfairness.agents.tool_bias import ToolBiasAuditor

    traces_a = [{"tool": "approve"}] * 198 + [{"tool": "escalate_to_human"}] * 2
    traces_b = [{"tool": "approve"}] * 200
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = ToolBiasAuditor(random_seed=42).analyze_tool_calls(traces_a, traces_b)
    rare = next(r for r in results if r.tool_name == "escalate_to_human")
    assert rare.disparity_ratio == pytest.approx(0.0, abs=1e-12)
    assert all(np.isnan(b) for b in rare.confidence_interval)
    assert any("not a zero-width interval" in str(w.message) for w in caught)


def test_tool_bias_control_a_varying_bootstrap_keeps_a_real_interval():
    from vfairness.agents.tool_bias import ToolBiasAuditor

    traces_a = [{"tool": "approve"}] * 150 + [{"tool": "escalate_to_human"}] * 50
    traces_b = [{"tool": "approve"}] * 180 + [{"tool": "escalate_to_human"}] * 20
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = ToolBiasAuditor(random_seed=1).analyze_tool_calls(traces_a, traces_b)
    rare = next(r for r in results if r.tool_name == "escalate_to_human")
    lo, hi = rare.confidence_interval
    assert np.isfinite(lo) and np.isfinite(hi) and lo < rare.disparity_ratio < hi
    assert rare.disparity_ratio == pytest.approx(20 / 50)


# ---------------------------------------------------------------------------
# AlertPayload.__repr__
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score,shown", [(float("nan"), "not computed"), (5.104, "5.10")])
def test_alert_payload_repr_names_an_uncomputed_score(score, shown):
    from datetime import datetime

    from vfairness.operations.monitoring.alerts import AlertPayload

    a = AlertPayload(
        alert_id="0123456789abcdef",
        timestamp=datetime(2026, 11, 30),
        severity="UNSCORED" if score != score else "HIGH",
        priority_score=score,
        metric_name="dp",
        affected_groups=["B"],
        drift_score=float("nan"),
        mean_shift=float("nan"),
        routing={},
        drift_event={},
        message="m",
    )
    assert f"score={shown}," in repr(a)
    assert "nan" not in repr(a)


# ---------------------------------------------------------------------------
# alternative_model_probe: reference decisions refused in their own words
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("levels", [["approve"], ["approve", "decline", "refer"]])
def test_multiplicity_refuses_reference_decisions_without_error_rate_words(levels):
    import pandas as pd

    from vfairness.evaluation.vfairness_metrics.multiplicity import alternative_model_probe

    rng = np.random.default_rng(7)
    n = 600
    df = pd.DataFrame(
        {
            "group": np.where(rng.random(n) < 0.5, "A", "B"),
            "s": rng.random(n),
            "y": (rng.random(n) < 0.5).astype(int),
            "dec": np.resize(np.array(levels), n),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = alternative_model_probe(
            df,
            label="y",
            protected_attribute="group",
            scores="s",
            decisions="dec",
            favourable_values={"dec": "approve"},
            random_state=7,
            n_bootstrap=50,
        )
    assert res["status"] == "could_not_check"
    assert f"holds {len(levels)} distinct value(s)" in res["reason"]
    assert "reference decisions" in res["reason"]
    assert "error rate" not in res["reason"]


# ---------------------------------------------------------------------------
# similarity_columns: a mostly-missing numeric column is not a category
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing_share", [0.55, 0.7, 0.95])
def test_similarity_leaves_out_a_mostly_missing_numeric_column(missing_share):
    import pandas as pd

    from vfairness.evaluation.vfairness_metrics.individual import similarity_columns

    rng = np.random.default_rng(int(missing_share * 100))
    n = 400
    band = rng.integers(1, 6, n).astype(float)
    band[rng.random(n) < missing_share] = np.nan
    df = pd.DataFrame(
        {"income_band": band, "age": rng.normal(40, 10, n), "region": rng.choice(list("NSEW"), n)}
    )
    assert df["income_band"].notna().mean() < 0.5
    spec = similarity_columns(df)
    assert all(col != "income_band" for _kind, col in spec), spec
    assert ("num", "age") in spec and ("cat", "region") in spec


def test_similarity_control_a_half_present_numeric_and_a_sparse_text_column_stay():
    import pandas as pd

    from vfairness.evaluation.vfairness_metrics.individual import similarity_columns

    rng = np.random.default_rng(3)
    n = 400
    band = rng.integers(1, 6, n).astype(float)
    band[: int(n * 0.4)] = np.nan
    text = rng.choice(list("abc"), n).astype(object)
    text[: int(n * 0.7)] = None
    df = pd.DataFrame({"income_band": band, "channel": text})
    assert similarity_columns(df) == [("num", "income_band"), ("cat", "channel")]


# ---------------------------------------------------------------------------
# role_decomposition._e_value at an extreme standardised difference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num,den,sd", [(1000.0, 0.0, 1.0), (0.0, 1000.0, 1.0), (1.0, 0.0, 1e-300)])
def test_e_value_of_an_extreme_difference_is_none_not_an_exception(num, den, sd):
    from vfairness.operations.causal.role_decomposition import _e_value

    assert _e_value(num, den, False, sd) is None


def test_e_value_control_ordinary_differences_keep_their_closed_form():
    import math

    from vfairness.operations.causal.role_decomposition import _e_value

    for d in (0.2, -0.5, 3.0, 300.0):
        rr = math.exp(0.91 * d)
        r = rr if rr >= 1 else 1 / rr
        expected = r + math.sqrt(r) * math.sqrt(r - 1)
        assert _e_value(d, 0.0, False, 1.0) == pytest.approx(expected, rel=1e-9)
    assert _e_value(0.3, 0.2, True, 1.0) == pytest.approx(1.5 + math.sqrt(1.5 * 0.5))


# ---------------------------------------------------------------------------
# experiment_results_to_svg: row significance, pinned in its own file
# ---------------------------------------------------------------------------


def _forest_markers(svg):
    import re

    out = []
    for m in re.finditer(
        r'<circle cx="[^"]+" cy="([^"]+)" r="(4|3\.5)" fill="([^"]+)"[^>]*?(stroke-width="1\.5")?/>',
        svg,
    ):
        if m.group(2) == "4":
            out.append("significant")
        elif m.group(4):
            out.append("undecided")
        else:
            out.append("not significant")
    return out


def test_experiment_rows_take_significance_from_the_flag_then_the_p_value_then_nothing():
    import re

    pytest.importorskip("jinja2")
    from vfairness.rendering.adapters_experimentation import experiment_results_to_svg

    rows = [
        # A reported flag wins over a p-value that would say otherwise.
        {
            "intersection": ("flag",),
            "effect": 0.20,
            "ci_lower": -0.05,
            "ci_upper": 0.45,
            "p_value": 0.30,
            "significant": True,
        },
        {
            "intersection": ("p_low",),
            "effect": 0.15,
            "ci_lower": 0.05,
            "ci_upper": 0.25,
            "p_value": 0.01,
        },
        {
            "intersection": ("p_high",),
            "effect": 0.05,
            "ci_lower": -0.10,
            "ci_upper": 0.20,
            "p_value": 0.40,
        },
        {
            "intersection": ("flag_false",),
            "effect": 0.30,
            "ci_lower": 0.10,
            "ci_upper": 0.50,
            "p_value": 0.001,
            "significant": False,
        },
        # Neither a flag nor a p-value: nobody decided.
        {"intersection": ("unknown",), "effect": 0.10, "ci_lower": -0.02, "ci_upper": 0.22},
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svg = experiment_results_to_svg({"intersection_effects": rows})
    assert _forest_markers(svg) == [
        "significant",
        "significant",
        "not significant",
        "not significant",
        "undecided",
    ]
    assert len(re.findall(r">SIGNIFICANT<", svg)) == 2
    assert len(re.findall(r">SIG \+ POWERED<", svg)) == 0


@pytest.mark.parametrize(
    "engine,badge",
    [
        (None, "could not be tested: no all-clear is claimed"),
        (False, "No significant disparity"),
        (np.bool_(False), "No significant disparity"),
        (True, "1 significant"),
    ],
)
def test_ci_chart_keeps_the_engines_could_not_check(engine, badge):
    pytest.importorskip("jinja2")
    from vfairness.rendering.adapters_fairness import confidence_intervals_to_svg

    report = {
        "metrics": {"demographic_parity_difference": 0.2},
        "metrics_with_ci": {
            "demographic_parity_difference": {
                "lower_bound": 0.1,
                "upper_bound": 0.3,
                "is_significant": engine,
            }
        },
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svg = confidence_intervals_to_svg(report)
    assert badge in svg
    if engine is None:
        assert "No significant disparity" not in svg


# ---------------------------------------------------------------------------
# KernelShapExplainer: a width-1 instance against a wider background
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("x", [1.0, [1.0], [[1.0]], [1.0, 2.0]])
def test_kernel_shap_refuses_an_instance_narrower_than_the_model(x):
    pytest.importorskip("shap")
    from sklearn.linear_model import LogisticRegression

    from vfairness.xai.explainers.shap_adapter import KernelShapExplainer

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    model = LogisticRegression().fit(X, (X[:, 0] + X[:, 1] > 0).astype(int))
    with pytest.raises(ValueError, match="one value per feature"):
        KernelShapExplainer().explain_local(
            model,
            x,
            X[:10],
            instance_id="i",
            subject_id="s",
            model_hash="m",
            data_hash="d",
            nsamples=50,
        )


def test_kernel_shap_control_a_full_width_instance_is_explained():
    pytest.importorskip("shap")
    from sklearn.linear_model import LogisticRegression

    from vfairness.xai.explainers.shap_adapter import KernelShapExplainer

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    model = LogisticRegression().fit(X, (X[:, 0] + X[:, 1] > 0).astype(int))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = KernelShapExplainer().explain_local(
            model,
            [1.0, 2.0, 3.0],
            X[:10],
            instance_id="i",
            subject_id="s",
            model_hash="m",
            data_hash="d",
            nsamples=50,
        )
    assert [a.feature for a in e.attributions] == ["f0", "f1", "f2"]
    assert all(np.isfinite(a.contribution) for a in e.attributions)
