"""G2-R2 fix, batch 01: the defect classes a second examiner found open a third time.

Each class is fixed at its source and pinned here through the callers that
publish it, with a healthy control beside every refusal:

1. ``_favourable.free_text_is_absent`` reads a field as its WORDS, so a
   placeholder typed with brackets, punctuation, quotes or fullwidth letters is
   empty; ``necessity_record_status`` end to end. Names use their own rule.
2. ``vacuous_bound_reason`` names both poles of every margin role, and
   ``ModelFairnessGate`` reports a margin no result can meet as could-not-check
   at all three entry points. Conflicting per-cell overrides take the strictest.
3. The bootstrap family has one rule for replicates that are not finite numbers.
4. ``explain_confidence_interval`` takes its parity value from the registry.
5. ``fairness_decomposition`` does not compare a group below 8 measured rows.
6. ``shapley_matrix`` max_rows, ``knn_consistency`` on one row.

Expected values are written out or recomputed independently, never read back
from the function under test.
"""

from __future__ import annotations

import datetime
import json
import math
import warnings

import numpy as np
import pytest

from vfairness.exceptions import ConfigurationError

# ===========================================================================
# 1. Free text, measured on a labelled set
# ===========================================================================

#: Nothing was written. Every one of these must read absent.
PLACEHOLDERS = [
    "",
    " ",
    "None",
    "None.",
    "(none)",
    "[none]",
    "<none>",
    "-none-",
    "'none'",
    '"None"',
    "nan",
    "-NaN",
    "NULL",
    "Nil",
    "nil.",
    "N/A",
    "N/A.",
    "n/a!",
    "(n/a)",
    "[n/a]",
    "'N/A'",
    "N / A",
    "n.a.",
    "NA",
    "#N/A",
    "#N/A N/A",
    "-1.#IND",
    "Ｎ／Ａ",
    "ｎ／ａ",
    "N​/A",
    "​",
    " N/A ",
    "Not applicable",
    "Not applicable.",
    "not available",
    "None given",
    "Unknown.",
    "unspecified",
    "missing",
    "Pending",
    "TBD",
    "TBD.",
    "TBA!",
    "TBC",
    "(TBC)",
    "to be confirmed",
    "To be announced.",
    "to follow",
    "TODO",
    "XXX",
    "undefined",
    "-",
    "\u2014",
    "\u2013",
    "?",
    "...",
    "N/A - TBD",
    "none / unknown",
    "N/A (not applicable)",
]

#: Something was written, however short or however it starts. Must read present.
ENTRIES = [
    "collective agreement, art. 4",
    "Fraud prevention",
    "North America office",
    "None of the applicants were refused on this basis",
    "TBC Bank",
    "TBC Bank internal policy",
    "Art. 6(1)(c) GDPR",
    "Tarif §5",
    "工资制度",
    "a",
    "7",
    "x1",
    "NAACP",
    "Nathan",
    "known",
    "unknown factor",
    "n/a, see the contract",
    "Not applicable to staff under 18, see section 4",
    "Pending court ruling 2026/114 upheld the scale",
    "Nil-rate band policy",
    "Na+ concentration screening",
    "Ｐａｙ ｓｃａｌｅ",
    "Missing-data imputation study, approved by the DPO",
    "TBA Corp merger clause",
]


@pytest.mark.parametrize("text", PLACEHOLDERS, ids=repr)
def test_a_placeholder_however_typed_is_absent(text):
    from vfairness._favourable import free_text_is_absent

    assert free_text_is_absent(text) is True


@pytest.mark.parametrize("text", ENTRIES, ids=repr)
def test_control_a_written_entry_is_present(text):
    from vfairness._favourable import free_text_is_absent

    assert free_text_is_absent(text) is False


def test_the_labelled_set_is_read_without_a_single_error():
    """The measurement, as one number per direction: 0 placeholders read as
    written, 0 entries read as empty. Before the fix 46 of 88 placeholders in the
    wider scratch set read as written; here the pinned subset must be exact."""
    from vfairness._favourable import free_text_is_absent

    missed = [p for p in PLACEHOLDERS if not free_text_is_absent(p)]
    refused = [e for e in ENTRIES if free_text_is_absent(e)]
    assert (missed, refused) == ([], [])


def _record(**over):
    from vfairness.preprocessing.bias_detection.absent_attributes import NECESSITY_FIELDS

    r = {f: "written down" for f in NECESSITY_FIELDS}
    r["deletion_date"] = "2099-06-30"
    r.update(over)
    return r


@pytest.mark.parametrize(
    "text",
    ["N/A.", "Not applicable.", "TBD.", "None.", "Nil", "(none)", "TBC", "Ｎ／Ａ", "[n/a]"],
)
def test_a_necessity_record_of_placeholders_is_not_complete(text):
    """The G2R2-01 and G2R2-05 repro end to end: every free-text field holds the
    placeholder, the deletion date lies in the future, and the record read valid
    and complete."""
    from vfairness.preprocessing.bias_detection.absent_attributes import (
        NECESSITY_FIELDS,
        necessity_record_status,
    )

    text_fields = [f for f in NECESSITY_FIELDS if f != "deletion_date"]
    record = _record(**{f: text for f in text_fields})
    r = necessity_record_status(record, as_of=datetime.date(2026, 12, 1))
    assert r["valid"] is False
    assert r["missing"] == text_fields
    assert "leaves empty" in r["reason"]


def test_control_a_filled_necessity_record_is_valid():
    from vfairness.preprocessing.bias_detection.absent_attributes import necessity_record_status

    r = necessity_record_status(
        _record(purpose="None of the applicants is scored on it; bias audit only"),
        as_of=datetime.date(2026, 12, 1),
    )
    assert r["valid"] is True and r["missing"] == []


@pytest.mark.parametrize("basis", ["(none)", "N/A.", "TBC", "Ｎ／Ａ"])
def test_a_placeholder_basis_is_no_basis(basis):
    from vfairness.evaluation.vfairness_metrics.regression import LegitimateFactor

    with pytest.raises(ValueError, match="basis"):
        LegitimateFactor("exp", basis)
    assert LegitimateFactor("exp", "Tarif §5, collective agreement").basis


def test_pulse_reads_a_placeholder_basis_as_missing():
    import pandas as pd

    from vfairness.operations.pulse.orchestrator import _legitimate_factor_gap_block

    work = pd.DataFrame({"education": [1.0, 2.0, 3.0], "g": ["a", "b", "a"]})
    inputs = {
        "legitimate_factors": ["education"],
        "legitimate_factor_basis": {"education": "(none)"},
    }
    out = _legitimate_factor_gap_block(work, np.ones(3), ["g"], inputs, "pay", 1)
    assert out["available"] is False and "['education']" in out["reason"]


@pytest.mark.parametrize("name", ["NA", "Na", "EU 2026", "TBC", "pay, company-wide", "合同"])
def test_a_factor_set_name_is_a_label(name):
    """'NA' is a region (North America): a name only has to tell sets apart."""
    from vfairness.evaluation.vfairness_metrics.regression import (
        LegitimateFactor,
        LegitimateFactorSet,
    )

    fs = LegitimateFactorSet(name, "1", (LegitimateFactor("exp", "law"),))
    assert fs.name == name


@pytest.mark.parametrize(
    "name", ["N/A", "(none)", "none", "nan", "", "  ", "-", "not applicable", "N/A.", None]
)
def test_a_factor_set_name_that_names_nothing_is_refused(name):
    from vfairness.evaluation.vfairness_metrics.regression import (
        LegitimateFactor,
        LegitimateFactorSet,
    )

    with pytest.raises(ValueError, match="a name is required"):
        LegitimateFactorSet(name, "1", (LegitimateFactor("exp", "law"),))


# ===========================================================================
# 2. Bounds: both poles of every margin role, through the gate
# ===========================================================================

DPD = "demographic_parity_difference"
DIR = "disparate_impact_ratio"


@pytest.mark.parametrize(
    "metric, bound, role, words",
    [
        (DPD, 1.5, "REQUIRED_IMPROVEMENT", "no result can meet it"),
        (DPD, 5.0, "REQUIRED_IMPROVEMENT", "no result can meet it"),
        (DPD, 1.0000001, "REQUIRED_IMPROVEMENT", "no result can meet it"),
        (DPD, np.float64(2.0), "REQUIRED_IMPROVEMENT", "no result can meet it"),
        (DIR, 2.0, "REQUIRED_IMPROVEMENT", "no result can meet it"),
        (DPD, -2.0, "ALLOWED_DEGRADATION", "every result exceeds it"),
        (DPD, -1.0000001, "ALLOWED_DEGRADATION", "every result exceeds it"),
        (DPD, -2.0, "REQUIRED_IMPROVEMENT", "no result can fall short of it"),
        (DPD, 2.0, "ALLOWED_DEGRADATION", "no result can exceed it"),
    ],
)
def test_a_margin_no_result_can_meet_is_named(metric, bound, role, words):
    from vfairness.evaluation.vfairness_metrics._metric_direction import (
        BoundRole,
        vacuous_bound_reason,
    )

    reason = vacuous_bound_reason(metric, bound, BoundRole[role])
    assert reason and words in reason


@pytest.mark.parametrize(
    "bound, role",
    [
        (1.0, "REQUIRED_IMPROVEMENT"),
        (0.5, "REQUIRED_IMPROVEMENT"),
        (0.0, "REQUIRED_IMPROVEMENT"),
        (-1.0, "ALLOWED_DEGRADATION"),
        (0.0, "ALLOWED_DEGRADATION"),
        (0.4, "ALLOWED_DEGRADATION"),
    ],
)
def test_control_a_margin_inside_the_range_is_usable(bound, role):
    from vfairness.evaluation.vfairness_metrics._metric_direction import (
        BoundRole,
        vacuous_bound_reason,
    )

    assert vacuous_bound_reason(DPD, bound, BoundRole[role]) is None


@pytest.mark.parametrize(
    "bound, role",
    [
        (1.0000001, "REQUIRED_IMPROVEMENT"),
        (1.0000001, "THRESHOLD"),
        (-1.0000001, "ALLOWED_DEGRADATION"),
    ],
)
def test_a_bound_is_printed_with_the_digits_that_set_it_apart_from_the_edge(bound, role):
    from vfairness.evaluation.vfairness_metrics._metric_direction import (
        BoundRole,
        vacuous_bound_reason,
    )

    metric = DIR if role == "THRESHOLD" else DPD
    reason = vacuous_bound_reason(metric, bound, BoundRole[role])
    assert repr(bound) in reason and "1.0000 " not in reason.split(" on a metric")[0]


def _fair_rows():
    y = np.tile([0, 1], 1000)
    g = np.array(["a"] * 1000 + ["b"] * 1000)
    return y, y.copy(), g


def _gate(**cfg):
    from vfairness.operations.cicd.gate import GateConfig, ModelFairnessGate

    return ModelFairnessGate(config=GateConfig(metrics=[DPD], thresholds={DPD: 0.1}, **cfg))


def _interval():
    from vfairness.operations.cicd.gate import MetricInterval

    return {
        DPD: MetricInterval(
            lower_90=0.0, upper_90=0.02, lower_95=0.0, upper_95=0.025, method="given"
        )
    }


def _rows_of(decision):
    return decision.metric_evaluations


MARGIN_CASES = [
    ({"require_improvement": True, "improvement_margin": 5.0}, "required improvement"),
    ({"require_improvement": True, "improvement_margin": 1.5}, "required improvement"),
    ({"allow_degradation_margin": -1.5}, "allowed degradation"),
]


@pytest.mark.parametrize("cfg, words", MARGIN_CASES)
@pytest.mark.parametrize("entry", ["evaluate", "evaluate_from_metrics"])
def test_a_margin_no_model_can_meet_is_could_not_check_not_a_measured_block(cfg, words, entry):
    """A model that improved from 0.5 to 0.0, the most a rate gap can improve,
    against a margin of 5.0 (a percent typed as 5): it read BLOCKED "did not
    improve by required margin", a measured fail on a bound no data can meet."""
    gate = _gate(**cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if entry == "evaluate":
            d = gate.evaluate(*_fair_rows(), baseline_metrics={DPD: 0.5})
        else:
            d = gate.evaluate_from_metrics(
                {DPD: 0.0}, baseline_metrics={DPD: 0.5}, intervals=_interval()
            )
    (e,) = _rows_of(d)
    assert d.approved is False
    assert e.verdict == "could_not_check"
    assert e.message.startswith(f"COULD NOT CHECK the {words}")
    assert "did not improve" not in e.message and "degraded beyond" not in e.message


@pytest.mark.parametrize(
    "cfg",
    [
        {"require_improvement": True, "improvement_margin": 0.4},
        {"allow_degradation_margin": -0.4},
        {"allow_degradation_margin": 0.0},
    ],
)
@pytest.mark.parametrize("entry", ["evaluate", "evaluate_from_metrics"])
def test_control_a_reachable_margin_still_approves_a_model_that_meets_it(cfg, entry):
    gate = _gate(**cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if entry == "evaluate":
            d = gate.evaluate(*_fair_rows(), baseline_metrics={DPD: 0.5})
        else:
            d = gate.evaluate_from_metrics(
                {DPD: 0.0}, baseline_metrics={DPD: 0.5}, intervals=_interval()
            )
    (e,) = _rows_of(d)
    assert d.approved is True and e.verdict == "within"


def test_control_a_reachable_margin_that_is_missed_is_a_measured_block():
    # G2-R3 re-audit (2026-12-01): this pinned margin 0.6 against a baseline of
    # 0.5 as a measured block, but a rate gap of 0.5 can improve by 0.5 at most, so
    # no model could meet 0.6 and the block graded nothing; it is could-not-check
    # now (tests/test_fix_g2r3_stats_gate.py). A baseline of 0.7 leaves room for
    # 0.6 and the fair model improves by 0.7, so the missed case is a margin of 0.6
    # against a model at 0.2: evaluate_from_metrics, as the fair rows give 0.0.
    from vfairness.operations.cicd.gate import GateConfig, MetricInterval, ModelFairnessGate

    gate = ModelFairnessGate(
        config=GateConfig(
            metrics=[DPD], thresholds={DPD: 0.3}, require_improvement=True, improvement_margin=0.6
        )
    )
    iv = {
        DPD: MetricInterval(
            lower_90=0.18, upper_90=0.22, lower_95=0.17, upper_95=0.23, method="given"
        )
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = gate.evaluate_from_metrics({DPD: 0.2}, baseline_metrics={DPD: 0.7}, intervals=iv)
    (e,) = _rows_of(d)
    assert d.approved is False and e.message == f"{DPD} did not improve by required margin"
    assert e.verdict != "could_not_check"


def _cells(rates=(0.58, 0.5, 0.5, 0.5)):
    a, b, y = [], [], []
    for (ga, gb), rate in zip(
        [(x, z) for x in ["female", "male"] for z in ["black", "white"]], rates
    ):
        k = int(round(rate * 300))
        a += [ga] * 300
        b += [gb] * 300
        y += [1] * k + [0] * (300 - k)
    return np.array(y), {"a": np.array(a, dtype=object), "b": np.array(b, dtype=object)}


def test_every_hierarchical_level_reads_an_unmeetable_margin_as_could_not_check():
    from vfairness.operations.cicd.gate import HierarchicalGateConfig

    # Every cell at the same rate, so no level fails on its threshold first (a
    # level that does keeps that reason and carries the margin as a warning).
    y, attrs = _cells(rates=(0.5, 0.5, 0.5, 0.5))
    gate = _gate(require_improvement=True, improvement_margin=5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = gate.evaluate_hierarchical(
            y, y, attrs, baseline_metrics={DPD: 0.5}, hierarchical_config=HierarchicalGateConfig()
        )
    assert d.approved is False
    rows = [e for level in d.level_results.values() for e in level.metric_evaluations]
    assert len(rows) >= 3
    assert all(e.verdict == "could_not_check" for e in rows)
    assert not any("did not improve" in e.message for e in rows)


@pytest.mark.parametrize("reverse", [False, True])
def test_two_cell_overrides_on_one_level_apply_the_strictest_in_either_order(reverse):
    """{'female_black': 0.01, 'male_white': 0.3} graded the level at 0.3 and
    APPROVED; the reverse key order BLOCKED. Now 0.01 either way, and said."""
    from vfairness.operations.cicd.gate import HierarchicalGateConfig, ModelFairnessGate

    y, attrs = _cells()
    over = [("female_black", {DPD: 0.01}), ("male_white", {DPD: 0.3})]
    if reverse:
        over.reverse()
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = gate.evaluate_hierarchical(
            y,
            y,
            attrs,
            hierarchical_config=HierarchicalGateConfig(
                check_overall=False,
                check_single_attributes=False,
                per_intersection_thresholds=dict(over),
            ),
        )
    (e,) = d.level_results["intersection:a_x_b"].metric_evaluations
    assert e.threshold == pytest.approx(0.01)
    assert d.approved is False
    conflict = [w for w in d.warnings if "disagree" in w]
    assert len(conflict) == 1 and "'female_black'" in conflict[0] and "'male_white'" in conflict[0]


def test_control_one_cell_override_applies_as_written_and_says_nothing():
    from vfairness.operations.cicd.gate import HierarchicalGateConfig, ModelFairnessGate

    y, attrs = _cells()
    gate = ModelFairnessGate(metrics=[DPD], thresholds={DPD: 0.1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = gate.evaluate_hierarchical(
            y,
            y,
            attrs,
            hierarchical_config=HierarchicalGateConfig(
                check_overall=False,
                check_single_attributes=False,
                per_intersection_thresholds={"male_white": {DPD: 0.3}},
            ),
        )
    (e,) = d.level_results["intersection:a_x_b"].metric_evaluations
    assert e.threshold == pytest.approx(0.3)
    assert d.approved is True
    assert not [w for w in d.warnings if "disagree" in w]


def test_a_ratio_override_conflict_takes_the_larger_minimum():
    from vfairness.operations.cicd.gate import _strictest_override

    chosen, warning = _strictest_override(DIR, "lvl", [("x", 0.8), ("y", 0.9)])
    assert chosen == 0.9 and "'y'" in warning
    chosen, warning = _strictest_override(DIR, "lvl", [("x", 0.8), ("y", 0.8)])
    assert chosen == 0.8 and warning is None
    chosen, warning = _strictest_override(DPD, "lvl", [("x", 0.1), ("y", float("nan"))])
    assert math.isnan(chosen) and warning


@pytest.mark.parametrize("value", [0.98, 0.5])
def test_evaluate_from_metrics_reads_a_minimum_above_the_range_as_could_not_check(value):
    """THE SECOND SITE'S OWN FAIL-ARM GUARD (G2R2-04: reverting it alone left every
    test green). A disparate_impact_ratio minimum of 1.2 is breached by every value,
    so a 0.98 and a 0.5 are both unchecked, not BEYOND."""
    from vfairness.operations.cicd.gate import MetricInterval, ModelFairnessGate

    gate = ModelFairnessGate(metrics=[DIR], thresholds={DIR: 1.2})
    iv = {
        DIR: MetricInterval(
            lower_90=value - 0.01,
            upper_90=value + 0.01,
            lower_95=value - 0.02,
            upper_95=value + 0.02,
            method="given",
        )
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = gate.evaluate_from_metrics({DIR: value}, intervals=iv)
    (e,) = d.metric_evaluations
    assert e.verdict == "could_not_check" and d.approved is False
    assert "no result can reach it" in e.message


def test_control_evaluate_from_metrics_still_reads_a_real_breach_as_beyond():
    from vfairness.operations.cicd.gate import MetricInterval, ModelFairnessGate

    gate = ModelFairnessGate(metrics=[DIR], thresholds={DIR: 0.8})
    iv = {
        DIR: MetricInterval(
            lower_90=0.48, upper_90=0.52, lower_95=0.47, upper_95=0.53, method="given"
        )
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = gate.evaluate_from_metrics({DIR: 0.5}, intervals=iv)
    (e,) = d.metric_evaluations
    assert e.verdict == "beyond" and d.approved is False


# ===========================================================================
# 3. The bootstrap family: one rule for replicates that are not finite
# ===========================================================================


def _strict(d):
    return json.loads(json.dumps(d, allow_nan=False))


def _assert_unchecked_with_count(res, expected_bad):
    d = _strict(res.to_dict())
    assert d["lower_bound"] is None and d["upper_bound"] is None
    assert d["is_significant"] is None
    assert d["metadata"]["could_not_check"] is True
    assert d["metadata"]["n_nonfinite_replicates"] == expected_bad
    assert f"{expected_bad} of " in d["metadata"]["could_not_check_reason"]
    assert d["point_estimate"] is not None and math.isfinite(d["point_estimate"])


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


@pytest.mark.parametrize("method", ["percentile", "basic", "bca"])
@pytest.mark.parametrize("seed", [0, 5])
def test_bootstrap_ci_with_infinite_replicates_is_could_not_check(method, seed):
    """A ratio finite on the data and infinite on the resamples that draw no
    non-zero row published [2.5, null] with no marker. The count is recomputed by
    replaying the generator."""
    from vfairness.evaluation.vfairness_metrics import _statistics as ST

    x = np.r_[np.zeros(18), 1.0, 2.0]
    b = 400
    res = _quiet(
        ST.bootstrap_ci, x, lambda a: 1.0 / np.mean(a), b, random_state=seed, method=method
    )
    rng = np.random.default_rng(seed)
    expected = sum(int(np.sum(x[rng.integers(0, 20, size=20)]) == 0) for _ in range(b))
    assert expected > 0
    assert res.point_estimate == pytest.approx(20 / 3)
    _assert_unchecked_with_count(res, expected)
    assert res.metadata["n_infinite_replicates"] == expected


def test_bootstrap_ci_with_undefined_replicates_is_could_not_check_too():
    from vfairness.evaluation.vfairness_metrics import _statistics as ST

    data = np.array([0.0, 0.0, 0.0, 0.0, 1.0])

    def stat(v):
        return float(np.mean(v)) if np.sum(v) > 0 else float("nan")

    b = 600
    res = _quiet(ST.bootstrap_ci, data, stat, n_bootstrap=b, random_state=0)
    rng = np.random.default_rng(0)
    expected = sum(int(np.sum(data[rng.integers(0, 5, size=5)]) == 0) for _ in range(b))
    _assert_unchecked_with_count(res, expected)
    assert res.metadata["n_undefined_replicates"] == expected


def test_stratified_bootstrap_ci_with_infinite_replicates_is_could_not_check():
    from vfairness.evaluation.vfairness_metrics import _statistics as ST

    g = np.array([0] * 20 + [1] * 20)
    y = np.r_[np.zeros(18), 1, 1, np.zeros(14), np.ones(6)]
    res = _quiet(
        ST.stratified_bootstrap_ci,
        y,
        g,
        lambda v, gg: v[gg == 1].mean() / v[gg == 0].mean(),
        n_bootstrap=400,
        random_state=0,
    )
    rng = np.random.default_rng(0)
    idx0, idx1 = np.flatnonzero(g == 0), np.flatnonzero(g == 1)
    expected = 0
    for _ in range(400):
        s0 = rng.choice(idx0, size=20, replace=True)
        rng.choice(idx1, size=20, replace=True)
        expected += int(y[s0].sum() == 0)
    assert res.point_estimate == pytest.approx(3.0)
    _assert_unchecked_with_count(res, expected)
    assert res.metadata["n_groups"] == 2


@pytest.mark.parametrize("method", ["bootstrap", "auto"])
def test_compute_metric_with_ci_with_infinite_replicates_is_could_not_check(method):
    from vfairness.evaluation.vfairness_metrics import _statistics as ST

    s = np.array(["a"] * 20 + ["b"] * 20)
    yp = np.r_[np.zeros(18), 1, 1, np.zeros(14), np.ones(6)]

    def metric(yt, yp_, s_):
        return yp_[s_ == "b"].mean() / yp_[s_ == "a"].mean()

    res = _quiet(
        ST.compute_metric_with_ci, metric, yp, yp, s, n_bootstrap=400, random_state=0, method=method
    )
    d = _strict(res.to_dict())
    assert res.point_estimate == pytest.approx(3.0)
    assert d["lower_bound"] is None and d["upper_bound"] is None and d["is_significant"] is None
    assert d["metadata"]["could_not_check"] is True
    assert d["metadata"]["n_infinite_replicates"] > 0
    assert d["metadata"]["group_sizes"] == {"a": 20, "b": 20}


def test_no_replicate_at_all_is_could_not_check():
    from vfairness.evaluation.vfairness_metrics import _statistics as ST

    s = np.array(["a"] * 50 + ["b"] * 50)
    yp = np.tile([0.0, 1.0], 50)
    res = _quiet(
        ST.compute_metric_with_ci,
        lambda yt, p, g: p[g == "a"].mean() - p[g == "b"].mean(),
        yp,
        yp,
        s,
        n_bootstrap=0,
        method="bootstrap",
    )
    assert res.metadata["could_not_check"] is True and res.is_significant is None


@pytest.mark.parametrize("method", ["percentile", "basic", "bca"])
def test_control_bootstrap_ci_on_healthy_data_is_measured(method):
    from vfairness.evaluation.vfairness_metrics import _statistics as ST

    data = np.arange(1.0, 21.0)
    res = _quiet(ST.bootstrap_ci, data, np.mean, 500, random_state=3, method=method)
    assert res.lower_bound < float(np.mean(data)) < res.upper_bound
    assert "could_not_check" not in res.metadata


def test_control_stratified_and_metric_ci_on_healthy_data_are_measured():
    from vfairness.evaluation.vfairness_metrics import _statistics as ST

    rng = np.random.default_rng(1)
    g = np.array([0] * 50 + [1] * 50)
    v = np.r_[rng.normal(0, 1, 50), rng.normal(1, 1, 50)]
    res = _quiet(
        ST.stratified_bootstrap_ci,
        v,
        g,
        lambda a, gg: a[gg == 0].mean() - a[gg == 1].mean(),
        n_bootstrap=500,
        random_state=0,
    )
    point = v[:50].mean() - v[50:].mean()
    assert res.point_estimate == pytest.approx(point)
    assert res.lower_bound < point < res.upper_bound and res.is_significant is True
    s = np.array(["a"] * 100 + ["b"] * 100)
    yp = np.r_[rng.random(100) < 0.6, rng.random(100) < 0.3].astype(float)
    res2 = _quiet(
        ST.compute_metric_with_ci,
        lambda yt, p, gg: p[gg == "a"].mean() - p[gg == "b"].mean(),
        yp,
        yp,
        s,
        n_bootstrap=500,
        random_state=0,
        method="bootstrap",
    )
    assert "could_not_check" not in res2.metadata
    assert res2.lower_bound < res2.point_estimate < res2.upper_bound


# ===========================================================================
# 4. explain_confidence_interval: the parity value comes from the registry
# ===========================================================================


@pytest.mark.parametrize(
    "name, expected",
    [
        ("demographic_parity_difference", 0.0),
        ("mae_parity_difference", 0.0),
        ("mean_prediction_difference", 0.0),
        ("error_rate_difference", 0.0),
        ("auroc_parity", 0.0),
        ("disparate_impact_ratio", 1.0),
        ("disparate_impact", 1.0),
        ("log_odds_ratio", 0.0),
        ("log_risk_ratio", 0.0),
        ("mean_absolute_error", None),
        ("expected_calibration_error", None),
        ("brier_score", None),
        ("calibration", None),
        ("worst_group_accuracy", None),
        ("adverse_impact", None),
        ("four_fifths", None),
        ("disparity_ratio", None),
    ],
)
def test_the_parity_value_registry(name, expected):
    from vfairness.evaluation.vfairness_metrics._metric_direction import parity_value

    assert parity_value(name) == expected


@pytest.mark.parametrize("name", ["log_odds_ratio", "log_risk_ratio"])
def test_a_log_ratio_is_read_against_zero(name):
    from vfairness.evaluation.vfairness_metrics.explainer import FairExplAIner

    inside = FairExplAIner().explain_confidence_interval(name, 0.0, -0.1, 0.1)
    assert inside.severity == "info" and "includes parity (0)" in inside.evaluation
    outside = FairExplAIner().explain_confidence_interval(name, 0.3, 0.1, 0.5)
    assert "excludes parity (0)" in outside.evaluation


@pytest.mark.parametrize(
    "name, ci",
    [
        ("mean_absolute_error", (1.2, 1.0, 1.4)),
        ("expected_calibration_error", (0.05, 0.02, 0.08)),
        ("brier_score", (0.2, 0.1, 0.3)),
        ("not_a_metric", (0.2, 0.1, 0.3)),
    ],
)
def test_an_error_metric_is_never_called_a_significant_disparity(name, ci):
    from vfairness.evaluation.vfairness_metrics.explainer import FairExplAIner

    e = FairExplAIner().explain_confidence_interval(name, *ci)
    assert e.severity == "could_not_check"
    assert "statistically significant" not in e.evaluation
    assert "COULD NOT CHECK significance" in e.evaluation


@pytest.mark.parametrize(
    "name, ci, word",
    [
        ("demographic_parity_difference", (0.1, 0.05, 0.15), "excludes zero"),
        ("mae_parity_difference", (0.1, -0.05, 0.15), "includes zero"),
        ("disparate_impact_ratio", (0.9, 0.85, 0.95), "excludes parity (1)"),
    ],
)
def test_control_a_disparity_interval_is_still_read(name, ci, word):
    from vfairness.evaluation.vfairness_metrics.explainer import FairExplAIner

    e = FairExplAIner().explain_confidence_interval(name, *ci)
    assert e.severity == "info" and word in e.evaluation


# ===========================================================================
# 5. fairness_decomposition: a group below the floor is not compared
# ===========================================================================


def _predict(X):
    return 1.0 / (1.0 + np.exp(-(X[:, 0] + 0.5 * X[:, 1])))


@pytest.mark.parametrize("seed", [1, 2])
def test_a_one_row_group_is_left_out_not_graded(seed):
    """The model is blind to the group: 'a' over the one-row 'c' read 'critical'
    (seed 2: 0.224) while the same rows without 'c' read 'low'."""
    from vfairness.evaluation.vfairness_metrics.fairness_decomposition import (
        MIN_GROUP_ROWS,
        fairness_decomposition,
    )

    X = np.random.default_rng(seed).normal(size=(401, 2))
    g = np.array(["a"] * 200 + ["b"] * 200 + ["c"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = fairness_decomposition(_predict, X, g, n_permutations=5, max_rows=401)
    assert MIN_GROUP_ROWS == 8 and r.min_group_size == 8
    assert {r.group_advantaged, r.group_disadvantaged} == {"a", "b"}
    assert r.groups_below_minimum == {"c": 1}
    assert any("'c' (1 row)" in str(w.message) for w in caught)
    assert any("'c' (1)" in n for n in r.notes)
    preds = _predict(X)
    hi, lo = (r.group_advantaged, r.group_disadvantaged)
    assert r.total_disparity == pytest.approx(preds[g == hi].mean() - preds[g == lo].mean())
    json.dumps(r.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "groups, advantaged",
    [
        (["a"] * 79 + ["b"], None),
        (["a"] * 7 + ["b"] * 7, None),
        (["a"] * 60 + ["b"] * 3 + ["c"] * 17, "b"),
    ],
)
def test_fewer_than_two_groups_above_the_floor_is_could_not_check(groups, advantaged):
    from vfairness.evaluation.vfairness_metrics.fairness_decomposition import fairness_decomposition

    X = np.random.default_rng(0).normal(size=(len(groups), 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="COULD NOT CHECK"):
            fairness_decomposition(
                _predict, X, np.array(groups), n_permutations=5, advantaged_group=advantaged
            )


def test_control_two_groups_at_the_floor_are_compared():
    from vfairness.evaluation.vfairness_metrics.fairness_decomposition import fairness_decomposition

    X = np.random.default_rng(3).normal(size=(16, 2))
    g = np.array(["a"] * 8 + ["b"] * 8)
    r = _quiet(fairness_decomposition, _predict, X, g, n_permutations=5)
    assert r.groups_below_minimum == {} and r.n_advantaged == 8 and r.n_disadvantaged == 8
    assert r.severity != "not_assessable"


@pytest.mark.parametrize(
    "kw",
    [
        {"max_rows": 0},
        {"max_rows": -3},
        {"max_rows": 2.5},
        {"max_rows": True},
        {"n_bootstrap": 1.5},
        {"n_bootstrap": -2},
    ],
)
def test_decomposition_budgets_are_whole_numbers(kw):
    from vfairness.evaluation.vfairness_metrics.fairness_decomposition import fairness_decomposition

    X = np.random.default_rng(0).normal(size=(40, 2))
    with pytest.raises(ConfigurationError):
        fairness_decomposition(
            _predict, X, np.array(["a"] * 20 + ["b"] * 20), n_permutations=5, **kw
        )


# ===========================================================================
# 6. shapley_matrix max_rows; knn_consistency on one row
# ===========================================================================


@pytest.mark.parametrize("max_rows", [0, -3, 1.5, True, float("nan"), "3"])
def test_shapley_matrix_max_rows_is_a_whole_number_of_at_least_one(max_rows):
    from vfairness.evaluation.vfairness_metrics.attribution import FeatureAttributionExplainer

    X = np.random.default_rng(0).normal(size=(10, 3))
    with pytest.raises(ConfigurationError, match="max_rows"):
        FeatureAttributionExplainer(lambda Z: Z @ np.array([1.0, 2.0, 3.0])).shapley_matrix(
            X, n_permutations=2, max_rows=max_rows
        )


@pytest.mark.parametrize("max_rows, rows", [(1, 1), (2, 2), (np.int64(4), 4), (2.0, 2), (None, 10)])
def test_control_shapley_matrix_with_a_whole_budget_attributes_that_many_rows(max_rows, rows):
    from vfairness.evaluation.vfairness_metrics.attribution import FeatureAttributionExplainer

    w = np.array([1.0, 2.0, 3.0])
    X = np.random.default_rng(0).normal(size=(10, 3))
    out = FeatureAttributionExplainer(lambda Z: Z @ w).shapley_matrix(
        X, background=X, n_permutations=2, max_rows=max_rows
    )
    assert out["n_rows"] == rows
    expected = (X[:rows] - X.mean(axis=0)) * w
    assert np.allclose(np.asarray(out["values"]), expected, atol=1e-9)


def test_knn_consistency_on_one_row_gives_the_real_reason():
    import pandas as pd

    from vfairness.evaluation.vfairness_metrics.individual import knn_consistency

    df = pd.DataFrame({"x": [1.0], "g": ["a"]})
    out = knn_consistency(df, [1], ["g"], k=3, min_rows=1)
    assert out["available"] is False and out["reason_code"] == "too_few_rows"
    assert "neighbour" in out["reason"] and "feature column" not in out["reason"]


def test_control_knn_consistency_on_two_rows_is_read():
    import pandas as pd

    from vfairness.evaluation.vfairness_metrics.individual import knn_consistency

    df = pd.DataFrame({"x": [1.0, 2.0], "g": ["a", "b"]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = knn_consistency(df, [1, 1], ["g"], k=3, min_rows=1)
    assert out["available"] is True and out["consistency"] == pytest.approx(1.0) and out["k"] == 1
