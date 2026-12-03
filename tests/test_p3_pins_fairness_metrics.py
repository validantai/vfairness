"""Pins for fairness-metrics units that were honest but held by no test that could fail.

Every unit here was graded SEMI-PROVEN: somebody ran it and judged it honest,
and no test went red when that behaviour was taken away. Each block below holds
the refusal on the input where the unit's own claim is undefined AND the exact
answer on input carrying a real difference, with the expected value worked out
in the test rather than copied from what the code returned. Each was then
sabotaged (the defect put back) and seen to fail.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics._statistics import (
    CAUTION_THRESHOLD,
    RELIABLE_THRESHOLD,
    UNDERPOWERED_THRESHOLD,
    reliability_tier,
)
from vfairness.evaluation.vfairness_metrics._validation import (
    reject_swapped_labels_and_scores,
    validate_binary_labels,
)
from vfairness.exceptions import InvalidDataError


def _recorded(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


# ---------------------------------------------------------------------------
# _statistics.reliability_tier
# ---------------------------------------------------------------------------


def test_reliability_tier_reads_each_threshold_on_both_sides():
    # The thresholds are read from the module so the test follows a deliberate
    # change of policy, and the boundaries are checked one row either side.
    for n, expected in [
        (RELIABLE_THRESHOLD + 1, "reliable"),
        (RELIABLE_THRESHOLD, "reliable"),
        (RELIABLE_THRESHOLD - 1, "caution"),
        (CAUTION_THRESHOLD, "caution"),
        (CAUTION_THRESHOLD - 1, "underpowered"),
        (UNDERPOWERED_THRESHOLD, "underpowered"),
        (UNDERPOWERED_THRESHOLD - 1, "invalid"),
        (1, "invalid"),
    ]:
        assert reliability_tier(n) == expected, n
    # numpy integers and a non-integral size fall in the same tiers.
    assert reliability_tier(np.int64(RELIABLE_THRESHOLD)) == "reliable"
    assert reliability_tier(CAUTION_THRESHOLD - 0.5) == "underpowered"


@pytest.mark.parametrize("n", [0, -3, float("nan"), float("-inf")])
def test_reliability_tier_never_calls_a_group_it_cannot_count_interpretable(n):
    """An empty group, a negative count and a NaN count are not a sample of any
    size. Written as a ladder of `n < threshold` tests instead, a NaN walks past
    every rung (each comparison is False) and lands on 'reliable'."""
    assert reliability_tier(n) == "invalid"


# ---------------------------------------------------------------------------
# _validation.reject_swapped_labels_and_scores
# ---------------------------------------------------------------------------

_LABELS = [0, 1, 0, 1, 1, 0]
_SCORES = [0.2, 0.9, 0.4, 0.7, 0.65, 0.1]


def test_reject_swapped_refuses_scores_passed_where_labels_belong():
    with pytest.raises(ValueError, match="y_true must be labels") as info:
        reject_swapped_labels_and_scores(_SCORES, _LABELS, caller="Opt")
    # The count of non-integral values is stated: all six of six here.
    assert "6 of 6 values are non-integral" in str(info.value)
    # One stray non-integral label among integers is still a refusal, with its count.
    with pytest.raises(ValueError, match="1 of 6 values are non-integral"):
        reject_swapped_labels_and_scores([0, 1, 0, 1, 0.5, 0], _SCORES, caller="Opt")


def test_reject_swapped_is_silent_on_the_documented_order():
    """OVER-CORRECTION CONTROL: labels first and a continuous score column second
    is the order the shapes can confirm, and it must pass with nothing said."""
    out, msgs = _recorded(reject_swapped_labels_and_scores, _LABELS, _SCORES, caller="Opt")
    assert out is None and msgs == []
    # Multiclass integer labels are labels too.
    out, msgs = _recorded(reject_swapped_labels_and_scores, [0, 2, 1, 2], _SCORES[:4], caller="Opt")
    assert out is None and msgs == []


@pytest.mark.parametrize(
    "y_true, y_prob, detail",
    [
        (_LABELS, [0, 1, 1, 0, 1, 0], "so does y_prob"),
        ([float("nan")] * 6, _SCORES, "y_true holds no finite values"),
        (_LABELS, "not an array", "y_prob could not be read as numbers"),
        ([], [], "could not be checked"),
    ],
)
def test_reject_swapped_says_when_the_order_could_not_be_checked(y_true, y_prob, detail):
    """Returning None here would read exactly like the checked pass above. The
    third state is the warning, and it names why."""
    out, msgs = _recorded(reject_swapped_labels_and_scores, y_true, y_prob, caller="Opt")
    assert out is None
    assert len(msgs) == 1
    assert "the argument ORDER could not be checked" in msgs[0]
    assert "not a clean bill of health" in msgs[0]
    assert detail in msgs[0]


# ---------------------------------------------------------------------------
# _validation.validate_binary_labels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "y",
    [
        np.array([0, 1, 2]),
        np.array([0.5, 1.0]),
        np.array([-1, 1]),
        np.array(["0", "1"]),
        np.array([0.0, 1.0, 2.0, np.nan]),
    ],
)
def test_validate_binary_labels_refuses_anything_that_is_not_zero_or_one(y):
    with pytest.raises(InvalidDataError, match="must contain only 0 and 1"):
        validate_binary_labels(y, "y_true")


@pytest.mark.parametrize(
    "y",
    [
        np.array([0, 1, 1, 0]),
        np.array([0.0, 1.0, np.nan]),
        np.array([True, False]),
        np.array([0, 1], dtype=np.float32),
        np.zeros(5),
    ],
)
def test_control_validate_binary_labels_accepts_every_binary_column(y):
    """OVER-CORRECTION CONTROL. A NaN in a float column is a missing label, which
    the caller's missing-value policy handles; it is not a third class."""
    assert validate_binary_labels(y, "y_true") is None


# ---------------------------------------------------------------------------
# analyzer.FairnessAnalyzer.compute_all_metrics, the REGRESSION half
#
# The classification half is pinned per metric and per frame in
# tests/test_bgl5_evaluation_1.py::TestComputeAllMetricsRefusesEachMetricByName.
# The regression half had no pin at the entry point at all.
# ---------------------------------------------------------------------------


def _regression_frame(infinite: bool):
    from vfairness.evaluation.vfairness_metrics.analyzer import FairnessAnalyzer

    rng = np.random.default_rng(2)
    groups = np.array(["A"] * 40 + ["B"] * 40)
    y = rng.normal(10, 2, 80)
    # B is predicted 1.5 too high on average: a real, findable gap.
    pred = y + np.where(groups == "A", rng.normal(0, 0.5, 80), rng.normal(1.5, 0.5, 80))
    if infinite:
        pred[0] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analyzer = FairnessAnalyzer(y, pred, groups, task_type="regression")
    return analyzer, y, pred, groups


def test_compute_all_metrics_names_every_regression_metric_it_could_not_measure():
    """One infinite prediction makes every regression gap inf, and inf WINS every
    threshold comparison. Each one must be named as unmeasured, with its reason,
    in the warning the entry point raises."""
    analyzer, *_ = _regression_frame(infinite=True)
    metrics, msgs = _recorded(analyzer.compute_all_metrics)
    assert set(metrics) == {
        "mae_parity_difference",
        "rmse_parity_difference",
        "mean_prediction_difference",
    }
    disclosure = [m for m in msgs if m.startswith("compute_all_metrics:")]
    assert len(disclosure) == 1, msgs
    assert "3 of 3 metric(s) could not be measured" in disclosure[0]
    for name in metrics:
        assert f"{name}=inf (infinite" in disclosure[0], name


def test_control_compute_all_metrics_measures_a_real_regression_gap_exactly():
    analyzer, y, pred, groups = _regression_frame(infinite=False)
    metrics, msgs = _recorded(analyzer.compute_all_metrics)
    err = np.abs(y - pred)
    sq = (y - pred) ** 2
    a, b = groups == "A", groups == "B"
    assert metrics["mae_parity_difference"] == pytest.approx(abs(err[a].mean() - err[b].mean()))
    assert metrics["rmse_parity_difference"] == pytest.approx(
        abs(math.sqrt(sq[a].mean()) - math.sqrt(sq[b].mean()))
    )
    assert metrics["mean_prediction_difference"] == pytest.approx(
        abs(pred[a].mean() - pred[b].mean())
    )
    assert metrics["mean_prediction_difference"] > 1.0
    assert not [m for m in msgs if m.startswith("compute_all_metrics:")]


# ---------------------------------------------------------------------------
# attribution.FeatureAttributionExplainer.shapley_matrix, the PARTIAL reference
# ---------------------------------------------------------------------------


def _partial_reference_world():
    rng = np.random.default_rng(7)
    n = 200
    X = rng.normal(0, 1, (n, 3))
    background = X.copy()
    background[:, 1] = np.nan  # no baseline exists for f1

    def imputing_predict(Z):
        Z = np.asarray(Z, dtype=float)
        Z = np.where(np.isnan(Z), 0.0, Z)
        return Z @ np.array([2.0, 0.5, 0.1])

    return X, background, imputing_predict


def test_shapley_matrix_carries_a_partial_reference_in_its_notes_on_every_call():
    """The disclosure was a warning only, and the returned dict's own `notes`
    stayed [], so the result read exactly like a clean run. Under Python's
    default filter a repeated warning is shown once per site, so from the second
    identical call on the result was the only channel left, and it was empty."""
    from vfairness.evaluation.vfairness_metrics.attribution import FeatureAttributionExplainer

    X, background, predict = _partial_reference_world()
    explainer = FeatureAttributionExplainer(predict, feature_names=["f0", "f1", "f2"])
    # Warnings switched OFF, as most callers run: the result is all that is left.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = [explainer.shapley_matrix(X[:2], background=background, n_permutations=4)]
        results.append(explainer.shapley_matrix(X[:2], background=background, n_permutations=4))
    for out in results:
        assert len(out["notes"]) == 1, out["notes"]
        assert "1 of 3 feature(s) (f1)" in out["notes"][0]
        assert "not a shift from the population" in out["notes"][0]
        # The features that do have a baseline are still measured, exactly: an
        # additive model's contribution is coef * (x - mean(background)).
        for i in range(2):
            assert out["values"][i][0] == pytest.approx(2.0 * (X[i, 0] - X[:, 0].mean()), abs=1e-9)
            assert out["values"][i][2] == pytest.approx(0.1 * (X[i, 2] - X[:, 2].mean()), abs=1e-9)


def test_control_shapley_matrix_on_a_full_reference_has_empty_notes():
    from vfairness.evaluation.vfairness_metrics.attribution import FeatureAttributionExplainer

    X, _background, predict = _partial_reference_world()
    explainer = FeatureAttributionExplainer(predict, feature_names=["f0", "f1", "f2"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = explainer.shapley_matrix(X[:3], background=X, n_permutations=4)
    assert out["notes"] == []
    for i in range(3):
        closed = float(X[i] @ np.array([2.0, 0.5, 0.1]))
        assert out["predictions"][i] == pytest.approx(closed, abs=1e-9)
        assert out["values"][i][1] == pytest.approx(0.5 * (X[i, 1] - X[:, 1].mean()), abs=1e-9)


@pytest.mark.parametrize("budget", [0, -1])
def test_shapley_matrix_refuses_a_budget_that_samples_no_ordering(budget):
    from vfairness.evaluation.vfairness_metrics.attribution import FeatureAttributionExplainer

    X, _background, predict = _partial_reference_world()
    out, msgs = _recorded(
        FeatureAttributionExplainer(predict).shapley_matrix,
        X[:2],
        background=X,
        n_permutations=budget,
    )
    assert all(math.isnan(v) for row in out["values"] for v in row)
    assert math.isnan(out["base_value"])
    assert all(math.isnan(p) for p in out["predictions"])
    assert out["notes"] and "not one ordering was sampled" in out["notes"][0]
    assert any("not one ordering was sampled" in m for m in msgs)


def test_fairness_decomposition_carries_the_attribution_disclosure():
    """The consumer one layer up. Its result is what a reader holds, and the
    attribution's note did not reach it."""
    from vfairness.evaluation.vfairness_metrics.fairness_decomposition import (
        fairness_decomposition,
    )

    rng = np.random.default_rng(7)
    n = 400
    protected = np.array(["a"] * 200 + ["b"] * 200)
    X = np.column_stack(
        [
            (protected == "b").astype(float) + rng.normal(0, 0.05, n),
            rng.normal(0, 1, n),
            np.full(n, np.nan),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fairness_decomposition(
            lambda Z: np.clip(0.2 + 0.6 * np.asarray(Z, dtype=float)[:, 0], 0, 1),
            X,
            protected,
            feature_names=["proxy", "neutral", "unrecorded"],
            max_rows=n,
        )
    carried = [note for note in result.notes if note.startswith("shapley_matrix: ")]
    assert len(carried) == 1 and "(unrecorded)" in carried[0], result.notes
    # And the real proxy is still measured and flagged.
    assert result.flagged_proxies == ["proxy"]


# ---------------------------------------------------------------------------
# explainer.FairExplAIner.explain_report and explainer.explain_fairness_report
# ---------------------------------------------------------------------------


def _band(value, thresholds):
    magnitude = abs(value)
    for limit, severity in (
        (thresholds["excellent"], "info"),
        (thresholds["acceptable"], "low"),
        (thresholds["concerning"], "medium"),
        (thresholds["critical"], "high"),
    ):
        if magnitude <= limit:
            return severity
    return "critical"


def _explain_both_ways(report):
    from vfairness.evaluation.vfairness_metrics.explainer import (
        FairExplAIner,
        explain_fairness_report,
    )

    return [
        ("method", _recorded(FairExplAIner().explain_report, report, include_statistical=False)),
        ("wrapper", _recorded(explain_fairness_report, report, include_statistical=False)),
    ]


def test_explain_report_grades_none_of_the_values_it_cannot_read():
    """A numpy boolean, a Python boolean, None, NaN and a string: none is a
    measured disparity, and each must get a could-not-check card, not the
    'Excellent!' card a 0 gets. The measured metric beside them is still graded."""
    report = {
        "metrics": {
            "demographic_parity_difference": np.False_,
            "equal_opportunity_difference": None,
            "predictive_parity_difference": float("nan"),
            "demographic_parity_ratio": "0.9",
            "false_positive_rate_difference": True,
            "equalized_odds_difference": 0.42,
        },
        "group_stats": {},
        "thresholds_used": {},
    }
    for surface, (out, msgs) in _explain_both_ways(report):
        cards = out["metrics"]
        assert set(cards) == set(report["metrics"]), surface
        for name in report["metrics"]:
            if name == "equalized_odds_difference":
                continue
            assert cards[name]["severity"] == "could_not_check", (surface, name)
            assert "COULD NOT CHECK" in cards[name]["evaluation"], (surface, name)
            assert "Excellent!" not in cards[name]["evaluation"], (surface, name)
        assert cards["equalized_odds_difference"]["severity"] == "critical", surface
        assert "NOT GRADED: 5 metric(s) were never compared to a threshold" in out["summary"]
        named = [m for m in msgs if "are not numbers" in m]
        assert len(named) == 1, (surface, msgs)
        for token in (
            "demographic_parity_difference=np.False_",
            "equal_opportunity_difference=None",
            "demographic_parity_ratio='0.9'",
        ):
            assert token in named[0], (surface, token)


def test_control_explain_report_grades_a_real_report_to_its_band():
    from vfairness.evaluation.vfairness_metrics.explainer import CLASSIFICATION_METRICS
    from vfairness.evaluation.vfairness_metrics.report import classification_fairness_report

    rng = np.random.default_rng(12)
    n = 300
    gender = np.where(rng.random(n) < 0.5, "F", "M")
    y_true = rng.integers(0, 2, n)
    y_pred = np.where(gender == "M", rng.random(n) < 0.8, rng.random(n) < 0.3).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = classification_fairness_report(y_true, y_pred, gender)
    dp = abs(y_pred[gender == "M"].mean() - y_pred[gender == "F"].mean())
    assert report["metrics"]["demographic_parity_difference"] == pytest.approx(dp)
    expected = _band(dp, CLASSIFICATION_METRICS["demographic_parity_difference"]["thresholds"])
    for surface, (out, msgs) in _explain_both_ways(report):
        card = out["metrics"]["demographic_parity_difference"]
        assert card["severity"] == expected == "critical", surface
        assert f"{dp:.4f}" in card["evaluation"], surface
        assert "could_not_check" not in {c["severity"] for c in out["metrics"].values()}
        assert "NOT GRADED" not in out["summary"]
        assert not [m for m in msgs if "are not numbers" in m], surface


# ---------------------------------------------------------------------------
# intersectional.generate_structured_findings, the no-inventory branch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "analysis, seen, excluded",
    [
        ({"all_groups": [], "excluded_groups": []}, 0, 0),
        (
            {
                "all_groups": [],
                "data_treatment": {"n_total_cells_seen": 3},
                "excluded_groups": [{"group": "B"}, {"group": "C"}],
            },
            3,
            2,
        ),
        (
            {
                "all_groups": [],
                "data_treatment": {"n_total_cells_seen": 2, "n_cells_included": None},
                "excluded_groups": [{"group": "B"}],
            },
            2,
            1,
        ),
    ],
)
def test_findings_do_not_count_cells_the_analysis_never_inventoried(analysis, seen, excluded):
    """The description already says WHY no cell was comparable is not known. The
    count beside it published 0 anyway, and with 3 seen and 2 excluded as small
    that 0 contradicted its own sibling numbers."""
    from vfairness.evaluation.vfairness_metrics.intersectional import (
        generate_structured_findings,
    )

    out, msgs = _recorded(generate_structured_findings, analysis)
    assert len(out) == 1
    entry = out[0]
    assert entry["type"] == "no_cells_analysed"
    assert "not known" in entry["description"]
    assert entry["metric_values"] == {
        "n_cells_analysed": None,
        "n_total_cells_seen": seen,
        "n_cells_excluded_small": excluded,
    }
    assert entry["p_value"] is None and entry["statistically_significant"] is None
    assert any("reports no cell inventory" in m for m in msgs)


def test_control_findings_still_count_the_cells_an_inventory_recorded():
    from vfairness.evaluation.vfairness_metrics.intersectional import (
        generate_structured_findings,
    )

    analysis = {
        "all_groups": [],
        "data_treatment": {"n_total_cells_seen": 3, "n_cells_included": 1},
        "excluded_groups": [{"group": "B"}, {"group": "C"}],
    }
    entry = _recorded(generate_structured_findings, analysis)[0][0]
    assert entry["metric_values"]["n_cells_analysed"] == 1
    assert "only 1 of the 3 cell(s)" in entry["description"]


# ---------------------------------------------------------------------------
# report.print_report, the Failed Metrics block
# ---------------------------------------------------------------------------


def _printed(report, capsys):
    from vfairness.evaluation.vfairness_metrics.report import print_report

    print_report(report)
    return capsys.readouterr().out


def test_print_report_prints_an_absent_failed_value_as_unknown_not_zero(capsys):
    report = {
        "task_type": "classification",
        "assessment": {
            "fairness_score": 0.5,
            "summary": "s",
            "failed_metrics": [
                {"metric": "demographic_parity_difference"},
                {"metric": "equal_opportunity_difference", "threshold": 0.1},
                {"metric": "equalized_odds_difference", "value": 0.31},
            ],
        },
        "metrics": {},
        "data_info": {},
    }
    out = _printed(report, capsys)
    block = out.split("Failed Metrics:")[1]
    assert "0.0000" not in block, block
    assert (
        "- demographic_parity_difference: unknown (not recorded) "
        "(threshold: unknown (not recorded))" in block
    )
    assert "- equal_opportunity_difference: unknown (not recorded) (threshold: 0.1000)" in block
    assert "- equalized_odds_difference: 0.3100 (threshold: unknown (not recorded))" in block


def test_control_print_report_prints_a_recorded_failure_to_four_places(capsys):
    value, threshold = 0.389521437466643, 0.1
    report = {
        "task_type": "classification",
        "assessment": {
            "fairness_score": 0.2,
            "summary": "s",
            "failed_metrics": [
                {"metric": "demographic_parity_difference", "value": value, "threshold": threshold},
                # A measured 0.0 is a value like any other and is printed as one.
                {"metric": "x_ratio", "value": 0.0, "threshold": 0.8},
            ],
        },
        "metrics": {},
        "data_info": {},
    }
    out = _printed(report, capsys)
    assert f"- demographic_parity_difference: {value:.4f} (threshold: {threshold:.4f})" in out
    assert "- x_ratio: 0.0000 (threshold: 0.8000)" in out
    assert "Fairness Score: 20.0%" in out
    assert "unknown (not recorded)" not in out


# ---------------------------------------------------------------------------
# visualization.plot_fairness_metrics: both halves, the per-bar marks AND the
# score line, each able to fail on its own
#
# plot_fairness_report and save_fairness_plots are pinned half by half in
# tests/test_bgl5_evaluation_1.py. This chart's score branch had no pin.
# ---------------------------------------------------------------------------


def _chart(kind):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from vfairness.evaluation.vfairness_metrics import visualization as VZ
    from vfairness.evaluation.vfairness_metrics.report import classification_fairness_report

    rng = np.random.default_rng(5)
    n = 200
    y = (rng.random(n) < 0.5).astype(int)
    pred = y.copy()
    groups = np.array(["a"] * 100 + ["b"] * 100)
    if kind == "single_group":
        groups = np.array(["a"] * n)
    elif kind == "gap":
        pred = np.concatenate([np.ones(100, dtype=int), np.zeros(100, dtype=int)])
    elif kind == "nobody_selected":
        pred = np.zeros(n, dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = classification_fairness_report(y, pred, groups)
        ax = VZ.plot_fairness_metrics(report)
    texts = [t.get_text() for t in ax.texts]
    heights = [bar.get_height() for bar in ax.containers[0]]
    import matplotlib.pyplot as plt

    plt.close("all")
    return report, pred, groups, texts, heights


def test_plot_fairness_metrics_withholds_the_score_and_every_bar_over_one_group():
    report, _pred, _groups, texts, heights = _chart("single_group")
    assert report["assessment"]["fairness_score"] is None, "fixture error"
    assert texts[0] == "NOT ASSESSABLE: no metric could be measured"
    assert not any("Overall Score" in t for t in texts), texts
    assert not any("%" in t for t in texts), texts
    assert sum("not measured" in t for t in texts) == len(report["metrics"]) == 5
    assert all(math.isnan(h) for h in heights)


def test_control_plot_fairness_metrics_draws_a_measured_score_and_measured_bars():
    report, pred, groups, texts, heights = _chart("gap")
    # a is selected always and b never: every rate-gap is total, and every one of
    # the four measured metrics fails its threshold, so 0 of 4 pass.
    dp = abs(pred[groups == "a"].mean() - pred[groups == "b"].mean())
    assert dp == 1.0
    names = list(report["metrics"])
    assert heights[names.index("demographic_parity_difference")] == pytest.approx(dp)
    assert texts[0] == "Overall Score: 0%"
    assert f"{dp:.3f}" in texts
    # Precision is undefined for b (it never predicts positive), and it is the one
    # bar marked.
    assert sum("not measured" in t for t in texts) == 1
    assert math.isnan(heights[names.index("predictive_parity_difference")])


def test_control_plot_fairness_metrics_draws_a_passing_score_beside_its_marks():
    report, _pred, _groups, texts, heights = _chart("nobody_selected")
    # Nobody is selected anywhere: three gaps are a measured 0.0 and pass; the
    # ratio (0/0) and precision cannot be measured. 3 of 3 measured pass.
    names = list(report["metrics"])
    measured = [n for n in names if not math.isnan(heights[names.index(n)])]
    assert sorted(measured) == [
        "demographic_parity_difference",
        "equal_opportunity_difference",
        "equalized_odds_difference",
    ]
    assert all(heights[names.index(n)] == 0.0 for n in measured)
    assert texts[0] == "Overall Score: 100%"
    assert sum("not measured" in t for t in texts) == 2
