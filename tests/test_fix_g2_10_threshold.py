"""G2-10 fix wave, post-processing threshold optimisation (2026-12-01).

The second examiner proved, by running, that the threshold classes weighted their
performance metrics and left every fairness rate unweighted (a weighted DP gap of
0.404 reported as 0.015, satisfied), that ThresholdOptimizer.fit cast NaN and
{1, 2}-coded labels to int unread, and that FeasibleThresholds still minted ``[]``
for an unassessed group through ``{} | ft`` and through a float-coded attribute's
keys. Expected values below are recomputed here, not read back from the code.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from vfairness.post_processing.threshold_optimization import (
    GroupThresholdOptimizer,
    ThresholdAnalyzer,
    ThresholdOptimizer,
)
from vfairness.post_processing.threshold_optimization.constraints import (
    FeasibleThresholds,
    compute_constraint_violation,
    find_feasible_thresholds,
)


def _data(seed=5):
    rng = np.random.default_rng(seed)
    s = np.array(["A"] * 200 + ["B"] * 200)
    p = rng.uniform(0.05, 0.95, 400)
    y = (rng.random(400) < p).astype(int)
    # Weight 9 on group B's high scores: the weighted population is not the rows.
    w = np.where((s == "B") & (p >= 0.5), 9.0, 1.0)
    return y, p, s, w


def _weighted_dp(p, s, w, t):
    d = (p >= t).astype(float)
    rates = [np.sum(w[s == g] * d[s == g]) / np.sum(w[s == g]) for g in ("A", "B")]
    return abs(rates[0] - rates[1]), rates


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


class TestTheWeightsReachTheFairnessSide:
    def test_analyze_threshold_reports_the_weighted_gap(self):
        y, p, s, w = _data()
        gap, rates = _weighted_dp(p, s, w, 0.5)
        assert gap > 0.3  # the fixture's premise: weighting changes the verdict
        v = _quiet(
            lambda: ThresholdAnalyzer(y, p, s, sample_weight=w).analyze_threshold(
                0.5, ["demographic_parity"]
            )
        ).constraint_violations["demographic_parity"]
        assert v.violation == pytest.approx(gap)
        assert v.group_metrics["A"] == pytest.approx(rates[0])
        assert v.group_metrics["B"] == pytest.approx(rates[1])
        assert v.is_satisfied is False

    def test_find_feasible_region_counts_weighted_feasibility(self):
        y, p, s, w = _data()
        region = _quiet(
            lambda: ThresholdAnalyzer(y, p, s, sample_weight=w).find_feasible_region(
                "demographic_parity", 0.05
            )
        )
        grid = np.linspace(0.01, 0.99, 100)
        hand = sum(1 for t in grid if _weighted_dp(p, s, w, t)[0] <= 0.05 + 1e-12)
        assert region.n_feasible == hand
        assert hand < 96  # 96 of 100 was the unweighted count published before

    def test_find_optimal_threshold_and_fit_choose_a_weighted_feasible_cut(self):
        y, p, s, w = _data()
        res = _quiet(
            lambda: ThresholdAnalyzer(y, p, s, sample_weight=w).find_optimal_threshold(
                "demographic_parity", "accuracy", 0.05
            )
        )
        assert res["is_feasible"] is True
        assert _weighted_dp(p, s, w, res["optimal_threshold"])[0] <= 0.05 + 1e-9
        opt = ThresholdOptimizer(constraint="demographic_parity", tolerance=0.05)
        _quiet(lambda: opt.fit(y_true=y, y_prob=p, sensitive_attr=s, sample_weight=w))
        t = opt.result_.global_threshold
        assert opt.result_.is_feasible is True
        assert _weighted_dp(p, s, w, t)[0] <= 0.05 + 1e-9
        assert opt.result_.constraint_violations[0].violation == pytest.approx(
            _weighted_dp(p, s, w, t)[0]
        )

    def test_group_optimizer_grades_its_thresholds_on_the_weighted_rates(self):
        y, p, s, w = _data()
        opt = GroupThresholdOptimizer(
            constraint="demographic_parity", tolerance=0.05, n_thresholds=10
        )
        _quiet(lambda: opt.fit(y_true=y, y_prob=p, sensitive_attr=s, sample_weight=w))
        th = opt.result_.group_thresholds
        d = np.where(s == "A", p >= th["A"], p >= th["B"]).astype(float)
        rates = [np.sum(w[s == g] * d[s == g]) / np.sum(w[s == g]) for g in ("A", "B")]
        assert opt.result_.constraint_violations[0].violation == pytest.approx(
            abs(rates[0] - rates[1])
        )

    @pytest.mark.parametrize(
        "bad, match",
        [
            (lambda w: np.where(w > 1, -1.0, 1.0), "negative"),
            (lambda w: np.where(w > 1, np.nan, 1.0), "not finite"),
            (lambda w: w[:-1], "399 value"),
            (lambda w: np.zeros_like(w), "every sample_weight is 0"),
        ],
    )
    def test_weights_that_cannot_weigh_are_refused(self, bad, match):
        y, p, s, w = _data()
        with pytest.raises(ValueError, match=match):
            ThresholdAnalyzer(y, p, s, sample_weight=bad(w))
        with pytest.raises(ValueError, match=match):
            ThresholdOptimizer().fit(y_true=y, y_prob=p, sensitive_attr=s, sample_weight=bad(w))

    def test_control_no_weights_and_unit_weights_give_the_plain_rates(self):
        y, p, s, _w = _data()
        plain = compute_constraint_violation(y, (p >= 0.5).astype(int), s, "equalized_odds")
        ones = compute_constraint_violation(
            y, (p >= 0.5).astype(int), s, "equalized_odds", sample_weight=np.ones(400)
        )
        d = (p >= 0.5).astype(int)
        hand_tpr = [d[(s == g) & (y == 1)].mean() for g in ("A", "B")]
        assert plain.group_metrics["A"]["tpr"] == pytest.approx(hand_tpr[0])
        assert ones.violation == pytest.approx(plain.violation)
        a = _quiet(
            lambda: ThresholdAnalyzer(y, p, s).analyze_threshold(0.5, ["demographic_parity"])
        )
        hand = abs((p[s == "A"] >= 0.5).mean() - (p[s == "B"] >= 0.5).mean())
        assert a.constraint_violations["demographic_parity"].violation == pytest.approx(hand)


class TestTheOptimizerFitsReadTheirLabels:
    @pytest.mark.parametrize("cls", [ThresholdOptimizer, GroupThresholdOptimizer])
    def test_nan_labels_are_refused(self, cls):
        """Measured before: 20 NaN labels read as 0 (platform dependent cast),
        is_feasible True, only numpy's cast warning."""
        y, p, s, _w = _data()
        holed = y.astype(float)
        holed[np.where(s == "B")[0][:20]] = np.nan
        with pytest.raises(ValueError, match="20 of 400 value"):
            cls(constraint="equal_opportunity").fit(y_true=holed, y_prob=p, sensitive_attr=s)

    @pytest.mark.parametrize("cls", [ThresholdOptimizer, GroupThresholdOptimizer])
    def test_a_1_2_coding_is_refused(self, cls):
        y, p, s, _w = _data()
        with pytest.raises(ValueError, match="not a 0 or 1"):
            cls(constraint="equal_opportunity").fit(y_true=y + 1, y_prob=p, sensitive_attr=s)

    def test_control_0_1_labels_in_any_dtype_fit_identically(self):
        y, p, s, _w = _data()
        out = []
        for labels in (y, y.astype(float), y.astype(bool)):
            opt = ThresholdOptimizer(constraint="equal_opportunity")
            _quiet(
                lambda opt=opt, labels=labels: opt.fit(y_true=labels, y_prob=p, sensitive_attr=s)
            )
            out.append((opt.result_.global_threshold, opt.result_.is_feasible))
        assert out[0] == out[1] == out[2]
        assert out[0][1] is True


class TestFeasibleThresholdsDoorsByValue:
    def _float_coded(self):
        rng = np.random.default_rng(1)
        y = np.r_[rng.integers(0, 2, 200), np.ones(200, dtype=int)]  # group 1.0: no negatives
        s = np.r_[np.zeros(200), np.ones(200)]
        return _quiet(
            lambda: find_feasible_thresholds(y, rng.uniform(0, 1, 400), s, "false_positive_parity")
        )

    @pytest.mark.parametrize("key", [1, np.int64(1), 1.0, "1.0", True])
    def test_a_float_coded_group_is_refused_under_every_spelling(self, key):
        ft = self._float_coded()
        assert "1.0" in ft.not_assessable
        with pytest.raises(KeyError, match="NOT assessed"):
            ft.get(key, [])
        with pytest.raises(KeyError, match="NOT assessed"):
            ft.copy().pop(key, [])
        f = ft.copy()
        with pytest.raises(KeyError, match="NOT assessed"):
            f.setdefault(key, [])
        assert dict(f) == dict(ft)  # nothing was inserted

    @pytest.mark.parametrize("key", [1.0, True, np.float32(1.0), "1"])
    def test_a_hand_built_mapping_matches_by_value(self, key):
        ft = FeasibleThresholds({"0": [0.3]}, not_assessable={"1": "no negatives"})
        with pytest.raises(KeyError, match="NOT assessed"):
            ft.get(key, [])

    def test_the_reflected_operator_keeps_not_assessable(self):
        ft = FeasibleThresholds({"a": [0.1, 0.2]}, not_assessable={"b": "no negatives"})
        merged = {} | ft
        assert isinstance(merged, FeasibleThresholds)
        assert merged.not_assessable == {"b": "no negatives"}
        with pytest.raises(KeyError, match="NOT assessed"):
            merged.get("b", [])
        other = {"a": [0.9], "c": [0.4]} | ft
        assert dict(other) == {"a": [0.1, 0.2], "c": [0.4]}  # ft wins, as dict.__or__ would
        assert (
            json.loads(json.dumps(merged.to_dict(), allow_nan=False))["all_groups_assessed"]
            is False
        )

    def test_control_assessed_groups_and_unknown_keys_behave_as_a_dict(self):
        ft = FeasibleThresholds({"0": [0.3], "a": [0.1]}, not_assessable={"1": "no negatives"})
        assert ft.get(0.0) == [0.3] and ft.get(0) == [0.3] and ft[0] == [0.3]
        assert ft.get("a") == [0.1]
        assert ft.get("zzz", "default") == "default"
        assert ft.get(2, []) == []
        assert ft.copy().pop("a") == [0.1]
        f = ft.copy()
        assert f.setdefault("new", [0.5]) == [0.5] and f["new"] == [0.5]
