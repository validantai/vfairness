"""Fix wave P2-04: the six monitoring defects the second examiner proved, and one more.

Each class pins one audit finding with the defect's own input, a healthy control
that proves real data is still measured, and expected values recomputed here
rather than copied from the output.

1. betting_fairness_audit: a refusal over zero comparisons carried
   ebh.alarm False; a family left uncompared was absent from the statement;
   a NaN decision read as unfavourable was unpinned.
2. FairnessMonitor.compute_equal_opportunity / compute_equalized_odds: a text
   label column ("1"/"0") was refused as "no positive label" while the guard
   had accepted it as labelled.
3. FairnessMonitorConfig: alert_threshold NaN or an infinity was accepted in
   silence and every window then read clean.
4. WindowMetrics: a NaN alert entry (a None after a CSV round trip) counted as
   a comparison that breached.
5. power_warning: a subgroup of 200 or more was cleared as adequately powered
   whatever the complement.
6. TemporalFairnessAnalyzer: several rows per date were counted as several
   days, and the lookback window was keyed on the incoming row's date.
"""

from __future__ import annotations

import io
import math
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics._statistics import (
    minimum_detectable_effect,
    power_warning,
)
from vfairness.operations.monitoring import betting_fairness_audit
from vfairness.operations.monitoring.tracker import (
    FairnessMonitor,
    FairnessMonitorConfig,
    TemporalFairnessAnalyzer,
    WindowMetrics,
)


def _caught(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        value = fn()
    return value, [str(x.message) for x in w]


# 1. betting_fairness_audit


def _two_group_stream(n, rate_a, rate_b, seed):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], size=n)
    p = np.where(g == "A", rate_a, rate_b)
    return pd.DataFrame({"g": g, "d": (rng.random(n) < p).astype(int)})


class TestBettingRefusalsCarryNoAlarmFlag:
    @pytest.mark.parametrize(
        "stream",
        [
            pd.DataFrame({"g": ["A"] * 50, "d": [1, 0] * 25}),
            pd.DataFrame({"g": ["A"] * 7, "d": [1, 1, 0, 1, 0, 0, 1]}),
            pd.DataFrame({"g": [None] * 40, "d": [1, 0] * 20}),
            pd.DataFrame({"g": pd.Series([], dtype=object), "d": pd.Series([], dtype=float)}),
        ],
        ids=["only-reference-50", "only-reference-7", "all-null-group", "zero-rows"],
    )
    def test_no_comparison_means_no_ebh_block(self, stream):
        out = betting_fairness_audit(stream, "g", decision="d")
        assert out["status"] == "could_not_check"
        assert "ebh" not in out
        assert out["comparisons"] == [] or all("group" not in c for c in out["comparisons"])

    def test_control_a_planted_gap_is_measured_and_alarms(self):
        out = betting_fairness_audit(_two_group_stream(4000, 0.6, 0.3, seed=3), "g", decision="d")
        assert out["status"] == "measured"
        assert out["ebh"]["alarm"] is True
        assert out["ebh"]["family_size"] == 1
        assert out["uncompared_families"] == []


class TestBettingNamesTheFamiliesItDidNotCompare:
    @staticmethod
    def _stream(seed):
        rng = np.random.default_rng(seed)
        n = 2000
        return pd.DataFrame(
            {
                "g": rng.choice(["A", "B"], n),
                "r": rng.choice(["X", "Y"], n),
                "d": rng.integers(0, 2, n),
            }
        )

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_a_family_with_no_reference_row_is_in_the_scope(self, seed):
        out = betting_fairness_audit(
            self._stream(seed), ["g", "r"], decision="d", reference={"g": "A", "r": "Z"}
        )
        assert out["status"] == "measured"
        assert out["ebh"]["family_size"] == 1
        assert [s["family"] for s in out["uncompared_families"]] == ["r"]
        assert "'Z'" in out["uncompared_families"][0]["reason"]
        assert "Not compared" in out["statement"]
        assert "r (the reference group 'Z'" in out["statement"]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_control_both_families_compared_says_nothing_is_missing(self, seed):
        out = betting_fairness_audit(
            self._stream(seed), ["g", "r"], decision="d", reference={"g": "A", "r": "X"}
        )
        assert out["status"] == "measured"
        assert out["ebh"]["family_size"] == 2
        assert out["uncompared_families"] == []
        assert "Not compared" not in out["statement"]


class TestBettingSkipsNanDecisions:
    @pytest.mark.parametrize("seed", [4, 5])
    def test_a_nan_decision_is_not_an_unfavourable_one(self, seed):
        df = _two_group_stream(3000, 0.5, 0.5, seed=seed)
        df["d"] = df["d"].astype(float)
        # Blank half of group B's favourable decisions: read as 0, B's rate
        # would fall to about 0.25; skipped, it stays near 0.5.
        b_fav = df.index[(df["g"] == "B") & (df["d"] == 1.0)]
        blank = b_fav[::2]
        df.loc[blank, "d"] = np.nan

        out = betting_fairness_audit(df, "g", decision="d", reference="A")
        comp = next(c for c in out["comparisons"] if c.get("group") == "B")
        kept_b = df.loc[(df["g"] == "B") & df["d"].notna(), "d"]
        assert out["n_rows_used"] == len(df) - len(blank)
        assert comp["n_group"] == len(kept_b)
        assert comp["rate_group"] == pytest.approx(float(kept_b.mean()), abs=1e-12)

    def test_control_without_nan_every_row_is_used(self):
        df = _two_group_stream(3000, 0.5, 0.5, seed=4)
        out = betting_fairness_audit(df, "g", decision="d", reference="A")
        comp = next(c for c in out["comparisons"] if c.get("group") == "B")
        b = df.loc[df["g"] == "B", "d"]
        assert out["n_rows_used"] == len(df)
        assert comp["rate_group"] == pytest.approx(float(b.mean()), abs=1e-12)


# 2. Text label columns in the two label-dependent metrics


def _labelled_frame(label_dtype, selected=(45, 5), n=50):
    rows = []
    for g, sel in zip(("A", "B"), selected):
        for i in range(n):
            rows.append({"group_g": g, "prediction": int(i < sel), "label": i % 2})
    df = pd.DataFrame(rows)
    if label_dtype == "str":
        df["label"] = df["label"].astype(str)
    elif label_dtype == "float":
        df["label"] = df["label"].astype(float)
    elif label_dtype == "bool":
        df["label"] = df["label"].astype(bool)
    return df


def _truth_gaps(selected, n=50):
    # Recomputed from the construction, not from the monitor: label = i % 2,
    # prediction = i < sel.
    tpr = {}
    fpr = {}
    for g, sel in zip(("A", "B"), selected):
        i = np.arange(n)
        pos, neg = i % 2 == 1, i % 2 == 0
        tpr[g] = float((i[pos] < sel).mean())
        fpr[g] = float((i[neg] < sel).mean())
    eo = max(tpr.values()) - min(tpr.values())
    eodds = max(eo, max(fpr.values()) - min(fpr.values()))
    return eo, eodds


class TestTextLabelsAreRead:
    @pytest.mark.parametrize("dtype", ["str", "int", "float", "bool"])
    @pytest.mark.parametrize("selected", [(45, 5), (30, 20), (25, 25)])
    def test_every_label_dtype_measures_the_same_gap(self, dtype, selected):
        mon = FairnessMonitor(
            config=FairnessMonitorConfig(
                min_samples=10, metrics_to_track=["equal_opportunity", "equalized_odds"]
            )
        )
        df = _labelled_frame(dtype, selected)
        eo, eodds = _truth_gaps(selected)
        got_eo, w1 = _caught(lambda: mon.compute_equal_opportunity(df, "group_g"))
        got_eodds, w2 = _caught(lambda: mon.compute_equalized_odds(df, "group_g"))
        assert got_eo == pytest.approx(eo, abs=1e-12)
        assert got_eodds == pytest.approx(eodds, abs=1e-12)
        assert w1 == [] and w2 == []

    def test_a_text_label_breach_reaches_the_window(self):
        mon = FairnessMonitor(
            config=FairnessMonitorConfig(
                min_samples=10, metrics_to_track=["equal_opportunity", "equalized_odds"]
            )
        )
        snap = mon.update_and_check(_labelled_frame("str"))
        assert snap.alerts == {
            "equal_opportunity_group_g": True,
            "equalized_odds_group_g": True,
        }
        assert snap.any_alert is True

    def test_a_label_that_is_not_binary_is_still_refused(self):
        mon = FairnessMonitor(config=FairnessMonitorConfig(min_samples=10))
        df = _labelled_frame("str")
        df.loc[df.index[:3], "label"] = "yes"
        for fn in (mon.compute_equal_opportunity, mon.compute_equalized_odds):
            value, warned = _caught(lambda fn=fn: fn(df, "group_g"))
            assert math.isnan(value)
            assert any("no usable ground-truth label" in m for m in warned), warned


# 3. FairnessMonitorConfig with a threshold that is not a number


def _unfair_window(n=50):
    rows = [{"group_g": "A", "prediction": int(i < 45)} for i in range(n)]
    rows += [{"group_g": "B", "prediction": int(i < 5)} for i in range(n)]
    return pd.DataFrame(rows)


class TestThresholdThatIsNotANumber:
    METRICS = ["disparate_impact", "demographic_parity"]

    @pytest.mark.parametrize("bound", [float("nan"), float("-inf"), float("inf"), np.nan])
    def test_it_warns_and_compares_nothing(self, bound):
        cfg, warned = _caught(
            lambda: FairnessMonitorConfig(alert_threshold=bound, metrics_to_track=self.METRICS)
        )
        assert any("not a finite number" in m for m in warned), warned
        mon = FairnessMonitor(config=cfg)
        snap, run_warned = _caught(lambda: mon.update_and_check(_unfair_window()))
        assert any("no metric in this window was compared" in m for m in run_warned)
        # The metrics are still measured; only the comparison is withheld.
        di = snap.metrics["disparate_impact_group_g"]
        assert di == pytest.approx(5 / 45, abs=1e-12)
        assert snap.metrics["demographic_parity_group_g"] == pytest.approx(0.8, abs=1e-12)
        assert snap.alerts == {}
        assert snap.any_alert is None
        assert sorted(snap.uncompared_metrics) == sorted(snap.metrics)
        assert snap.to_dict()["n_compared"] == 0

    def test_a_bound_changed_after_construction_is_caught_at_the_window(self):
        mon = FairnessMonitor(config=FairnessMonitorConfig(metrics_to_track=self.METRICS))
        mon.config.alert_threshold = float("nan")
        snap, warned = _caught(lambda: mon.update_and_check(_unfair_window()))
        assert snap.alerts == {} and snap.any_alert is None
        assert any("no metric in this window was compared" in m for m in warned)

    @pytest.mark.parametrize("bound", [0.8, 0.9, 0.5])
    def test_control_a_real_bound_still_alerts(self, bound):
        cfg, warned = _caught(
            lambda: FairnessMonitorConfig(alert_threshold=bound, metrics_to_track=self.METRICS)
        )
        assert warned == []
        snap = FairnessMonitor(config=cfg).update_and_check(_unfair_window())
        # DI 0.111 < bound and |DP| 0.8 > 1 - bound for every bound here.
        assert snap.alerts == {
            "disparate_impact_group_g": True,
            "demographic_parity_group_g": True,
        }
        assert snap.any_alert is True

    def test_control_the_vacuous_finite_bound_keeps_its_own_warning(self):
        _, warned = _caught(lambda: FairnessMonitorConfig(alert_threshold=-1.0))
        assert warned and not any("not a finite number" in m for m in warned)


# 4. WindowMetrics with a missing-value alert entry


def _window(alerts, metrics=None):
    metrics = metrics if metrics is not None else {k: 0.1 for k in alerts}
    return WindowMetrics("x", datetime(2025, 1, 1), 10, metrics, {}, alerts)


class TestMissingAlertIsNotAComparison:
    @pytest.mark.parametrize(
        "missing", [None, float("nan"), np.nan, np.float64("nan"), pd.NA, pd.NaT]
    )
    def test_each_missing_spelling_is_uncompared(self, missing):
        d = _window({"a": missing}).to_dict()
        assert d["any_alert"] is None
        assert d["n_compared"] == 0
        assert d["uncompared_metrics"] == ["a"]

    def test_mixed_window_counts_only_real_results(self):
        w = _window({"a": False, "b": float("nan"), "c": np.False_})
        assert w.any_alert is False
        assert w.to_dict()["n_compared"] == 2
        assert w.uncompared_metrics == ["b"]

    @pytest.mark.parametrize(
        "alerts, expect",
        [({"a": False}, False), ({"a": True}, True), ({"a": np.True_, "b": False}, True)],
    )
    def test_control_real_results_still_decide(self, alerts, expect):
        w = _window(alerts)
        assert w.any_alert is expect
        assert w.to_dict()["n_compared"] == len(alerts)
        assert w.uncompared_metrics == []

    def test_a_clean_window_read_back_from_csv_stays_clean(self):
        # A custom metric is never compared, so its history row carries alert
        # None, which the CSV writes as an empty cell and reads back as NaN.
        mon = FairnessMonitor(
            config=FairnessMonitorConfig(min_samples=10, metrics_to_track=["disparate_impact"]),
            custom_metrics={"custom": lambda df: 0.5},
        )
        rows = [{"group_g": g, "prediction": int(i < 25)} for g in "AB" for i in range(50)]
        mon.update_and_check(pd.DataFrame(rows))
        hist = mon.get_metric_history()
        back = pd.read_csv(io.StringIO(hist.to_csv(index=False)))
        rebuilt = WindowMetrics(
            "x",
            datetime(2025, 1, 1),
            100,
            dict(zip(back["metric"], back["value"])),
            {},
            dict(zip(back["metric"], back["alert"])),
        )
        live = mon._history[-1]
        assert back["alert"].isna().sum() == 1
        assert live.any_alert is False
        assert rebuilt.any_alert is False
        assert rebuilt.to_dict()["n_compared"] == live.to_dict()["n_compared"]
        assert sorted(rebuilt.uncompared_metrics) == sorted(live.uncompared_metrics)

    def test_the_dashboard_renderer_reads_it_the_same_way(self, monkeypatch):
        import vfairness.rendering.adapters_monitoring as am

        seen = {}

        def capture(template, data, **kw):
            seen.update(data)
            return "<svg/>"

        monkeypatch.setattr(am, "render_svg", capture)

        class _Win:
            metrics = {"a": 0.1, "b": 0.2}
            alerts = {"a": float("nan"), "b": False}
            group_rates = {}
            any_alert = None
            sample_count = 10
            timestamp = datetime(2025, 1, 1)

        am.monitoring_dashboard_to_svg(_Win())
        assert seen["n_checked"] == 1
        assert seen["n_alerts"] == 0
        assert seen["any_alert"] is False

    def test_the_store_records_no_determination_for_it(self):
        from vfairness.operations.reporting.store import MetricsStore

        store = MetricsStore()
        store.ingest_window_metrics(
            _window({"a": float("nan"), "b": False, "c": True}, {"a": 0.1, "b": 0.2, "c": 0.9})
        )
        by_name = {r.metric_name: r.alert for r in store._records}
        assert by_name["a"] is None
        assert by_name["b"] is False and by_name["c"] is True


# 5. power_warning: no clearance from the subgroup size alone


def _band(n1, n2):
    """Independent recomputation of the band from the two-proportion MDE formula."""
    from scipy.stats import norm

    mde = (norm.ppf(0.975) + norm.ppf(0.80)) * math.sqrt(0.25 * (1 / n1 + 1 / n2))
    if mde >= 1.0:
        return "none", mde
    if mde > 0.20:
        return "very_low", mde
    if mde > 0.10:
        return "limited", mde
    return "adequate", mde


def _read(text):
    if text is None:
        return "adequate"
    if text.startswith("Very low"):
        return "very_low"
    if text.startswith("Limited"):
        return "limited"
    if text.startswith("NO detectable"):
        return "none"
    return "could_not_check"


class TestPowerWarningGradesTheDesign:
    @pytest.mark.parametrize(
        "group, total",
        [(200, 202), (200, 203), (1000, 1005), (950, 1000), (300, 400), (500, 560)],
    )
    def test_a_large_subgroup_beside_a_small_complement_is_not_cleared(self, group, total):
        band, mde = _band(group, total - group)
        assert band in ("very_low", "limited")
        assert _read(power_warning(group, total)) == band
        assert minimum_detectable_effect(group, total - group) == pytest.approx(mde, rel=1e-9)

    def test_the_verdict_no_longer_jumps_at_two_hundred(self):
        assert _read(power_warning(199, 201)) == _read(power_warning(200, 202)) == "very_low"

    @pytest.mark.parametrize(
        "group, total",
        [
            (250, 100000),
            (1000, 100000),
            (5000, 10000),
            (150, 1000),
            (30, 100),
            (200, 1200),
            (199, 100000),
        ],
    )
    def test_control_every_pair_takes_the_band_its_floor_gives(self, group, total):
        band, _ = _band(group, total - group)
        assert _read(power_warning(group, total)) == band

    def test_control_a_well_powered_design_is_still_cleared(self):
        assert power_warning(250, 100000) is None
        assert power_warning(5000, 10000) is None

    def test_the_intersectional_finding_publishes_the_floor_over_the_complement(self):
        from vfairness.evaluation.vfairness_metrics.intersectional import (
            generate_structured_findings,
        )

        groups = [
            {
                "group": "a",
                "positive_rate": 0.30,
                "ground_truth_rate": 0.30,
                "prediction_delta": 0.0,
                "false_positive_rate": 0.1,
                "size": 100,
            },
            {
                "group": "b",
                "positive_rate": 0.60,
                "ground_truth_rate": 0.30,
                "prediction_delta": 0.30,
                "false_positive_rate": 0.1,
                "size": 300,
            },
        ]
        inter = {
            "all_groups": groups,
            "overall_rate": 0.525,
            "max_disparity": 0.0,
            "max_ground_truth_disparity": 0.0,
        }
        findings = generate_structured_findings(inter)
        over = [f for f in findings if f["groups"] == ["b"] and "minimum_detectable_effect" in f]
        assert over, findings
        _, mde_complement = _band(300, 100)
        for f in over:
            assert f["minimum_detectable_effect"] == pytest.approx(mde_complement, abs=1e-4)
            assert f["power_warning"].startswith("Limited")


# 6. TemporalFairnessAnalyzer counts calendar days


METRIC = "demographic_parity"


def _analyzer(pairs, lookback_days=400):
    a = TemporalFairnessAnalyzer(lookback_days=lookback_days)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for d, v in pairs:
            a.update_daily_metrics(pd.Timestamp(d), {METRIC: v})
    return a


class TestRowsAreNotDays:
    def test_two_calendar_days_do_not_make_a_trend(self):
        a = _analyzer(
            [
                ("2025-03-01", 0.10),
                ("2025-03-01", 0.11),
                ("2025-03-01", 0.12),
                ("2025-03-02", 0.20),
                ("2025-03-02", 0.21),
            ]
        )
        (direction, slope), warned = _caught(lambda: a.detect_trend(METRIC))
        assert direction == "not_assessed" and math.isnan(slope)
        assert any("2 calendar day(s), 5 needed" in m for m in warned), warned

    def test_two_calendar_days_do_not_make_a_weekday_comparison(self):
        pairs = [("2025-03-03", 0.1)] * 7 + [("2025-03-04", 0.3)] * 7
        (degraded, worst), warned = _caught(
            lambda: _analyzer(pairs).detect_weekly_degradation(METRIC)
        )
        assert degraded is None and math.isnan(worst)
        assert any("2 calendar day(s)" in m for m in warned), warned

    def test_a_trend_over_repeated_days_is_fitted_to_daily_means(self):
        base = pd.Timestamp("2025-03-03")
        pairs = []
        for d in range(8):
            for k in range(1 + d % 3):
                pairs.append((base + pd.Timedelta(days=d), 0.02 * d + 0.01 * k))
        frame = pd.DataFrame(pairs, columns=["date", "v"])
        daily = frame.groupby("date")["v"].mean()
        t = (daily.index - daily.index[0]).days.to_numpy(dtype=float)
        expected = float(np.polyfit(t, daily.to_numpy(), 1)[0])
        (direction, slope), warned = _caught(lambda: _analyzer(pairs).detect_trend(METRIC))
        assert direction == "increasing"
        assert slope == pytest.approx(expected, rel=1e-9)
        assert any("same-day rows were averaged" in m for m in warned)

    def test_the_summary_counts_days_and_rows_apart(self):
        a = _analyzer([("2025-03-01", 0.1), ("2025-03-01", 0.3), ("2025-03-02", 0.2)])
        s, _ = _caught(lambda: a.get_metric_summary(METRIC))
        assert s["n_days"] == 2 and s["n_rows"] == 3
        assert s["mean"] == pytest.approx(0.2) and s["min"] == pytest.approx(0.1)

    def test_a_repeated_date_is_announced_at_ingest(self):
        a = TemporalFairnessAnalyzer()
        _, first = _caught(lambda: a.update_daily_metrics(pd.Timestamp("2025-03-01"), {METRIC: 1}))
        _, again = _caught(lambda: a.update_daily_metrics(pd.Timestamp("2025-03-01"), {METRIC: 2}))
        assert first == []
        assert any("already holds a row" in m for m in again), again

    @pytest.mark.parametrize("n_days, slope_per_day", [(5, 0.01), (14, -0.002), (30, 0.004)])
    def test_control_one_row_per_day_is_measured_in_silence(self, n_days, slope_per_day):
        base = pd.Timestamp("2025-01-06")
        values = [0.3 + slope_per_day * i for i in range(n_days)]
        a = TemporalFairnessAnalyzer()
        _, ingest = _caught(
            lambda: [
                a.update_daily_metrics(base + pd.Timedelta(days=i), {METRIC: v})
                for i, v in enumerate(values)
            ]
        )
        (direction, slope), warned = _caught(lambda: a.detect_trend(METRIC))
        assert ingest == [] and warned == []
        assert slope == pytest.approx(slope_per_day, rel=1e-9)
        assert direction == ("increasing" if slope_per_day > 0 else "decreasing")
        assert a.get_metric_summary(METRIC)["n_days"] == n_days


class TestLookbackIsMeasuredFromTheNewestDate:
    def test_a_backfill_outside_the_window_is_not_kept(self):
        a = TemporalFairnessAnalyzer(lookback_days=5)
        a.update_daily_metrics(pd.Timestamp("2025-03-10"), {METRIC: 0.1})
        _, warned = _caught(
            lambda: a.update_daily_metrics(pd.Timestamp("2025-01-01"), {METRIC: 0.9})
        )
        assert list(a.to_dataframe()["date"]) == [pd.Timestamp("2025-03-10")]
        assert any("was not kept" in m for m in warned), warned

    def test_a_backfill_inside_the_window_is_kept(self):
        a = TemporalFairnessAnalyzer(lookback_days=5)
        a.update_daily_metrics(pd.Timestamp("2025-03-10"), {METRIC: 0.1})
        _, warned = _caught(
            lambda: a.update_daily_metrics(pd.Timestamp("2025-03-07"), {METRIC: 0.2})
        )
        assert list(a.to_dataframe()["date"]) == [
            pd.Timestamp("2025-03-07"),
            pd.Timestamp("2025-03-10"),
        ]
        assert warned == []

    def test_control_forward_order_prunes_as_before(self):
        a = _analyzer(
            [(pd.Timestamp("2025-01-01") + pd.Timedelta(days=i), float(i)) for i in range(10)],
            lookback_days=5,
        )
        assert list(a.to_dataframe()[METRIC]) == [5.0, 6.0, 7.0, 8.0, 9.0]
