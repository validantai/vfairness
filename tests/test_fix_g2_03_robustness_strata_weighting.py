"""G2-03 fix wave (2026-12-01): what the second examiner proved in batch G2-03.

Twelve grades were overturned to DEFECT OPEN:

* robustness: ``comprehensive_fairness_test`` dropped an unknown metric name
  without a trace; ``contingency_test`` refused 190 testable rows because a
  missing group label made an empty column, refused text "1"/"0" as "no
  observations" and left out a NaN or a third code without a word.
* root_cause: ``disparity_root_cause`` read status measured with a NaN gap
  for n_seeds 0 and min_group_size 0.
* small_groups: ``intersection_cell_counts`` counted a score column or a third
  code under a declared favourable value, and measured zero rows;
  ``pooled_group_rates`` truncated ``Decimal("2.5")`` to 2.
* stratified: ``stratified_disparity`` drew a zero-width Wald interval at
  rates 0 and 1 and read it against the CMH test as "the strata account for
  it" over one stratum; ``stratified_disparity_screen`` said not_shown over a
  candidate it never checked, and gave no reason when it could not check.
* visualization: ``plot_confidence_intervals`` labelled every interval 95%.
* weighting: ``design_group_rates``, ``design_difference``,
  ``design_wald_test`` and ``poststratified_disparity`` treated the variance
  of a group whose outcome does not vary as an exact 0 (p 1.26e-120 for 3 of
  3 against 167 of 397, where Fisher's exact test gives 0.076).

And four out-of-batch findings: ``sensitivity_analysis`` with a NaN
threshold, ``subgroup_robustness_audit`` with an unreadable metric, ``rake``
saying raked while not converged, and ``save_fairness_plots`` writing a blank
CI file. Every block holds a healthy control beside the defect, so a guard that
refused everything would fail too.
"""

from __future__ import annotations

import json
import math
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.evaluation.vfairness_metrics import robustness as RB
from vfairness.evaluation.vfairness_metrics import small_groups as SG
from vfairness.evaluation.vfairness_metrics import stratified as ST
from vfairness.evaluation.vfairness_metrics import weighting as WT
from vfairness.exceptions import ConfigurationError


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _wilson(k: int, n: float, z: float):
    """Wilson score limits, written out here, not taken from the library."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


Z95 = float(stats.norm.ppf(0.975))


# ---------------------------------------------------------------------------
# weighting: a group whose outcome does not vary has no variance estimate
# ---------------------------------------------------------------------------


def _small_constant_group(n_b: int = 3, seed: int = 6):
    rng = np.random.default_rng(seed)
    ya = np.zeros(397)
    ya[rng.choice(397, 167, replace=False)] = 1
    return np.r_[ya, np.ones(n_b)], np.r_[["a"] * 397, ["b"] * n_b]


class TestConstantGroupVariance:
    def test_the_constant_group_has_no_se_and_keeps_its_wilson_interval(self):
        y, g = _small_constant_group()
        est = WT.design_group_rates(y, g)
        b = est["groups"]["b"]
        assert b["se"] is None and "all 3 rows of 'b'" in b["variance_reason"]
        lo, hi = _wilson(3, 3, Z95)
        assert b["interval"][0] == pytest.approx(lo, abs=1e-9) == pytest.approx(0.4385, abs=1e-4)
        assert b["interval"][1] == 1.0
        names = est["names"]
        j = names.index("b")
        assert all(est["covariance"][j][i] is None for i in range(len(names)))
        assert all(est["covariance"][i][j] is None for i in range(len(names)))
        # Control: the group that varies is measured, its variance recomputed
        # from the linearised influence values (C / (C - 1) sum u^2).
        a = est["groups"]["a"]
        p_a = 167 / 397
        var_a = 400 / 399 * float(np.sum(((y[:397] - p_a) / 397) ** 2))
        assert a["variance_reason"] is None
        assert a["se"] == pytest.approx(math.sqrt(var_a), rel=1e-9)
        json.dumps(est, allow_nan=False)

    def test_no_wald_interval_or_test_is_built_on_it(self):
        y, g = _small_constant_group()
        est = WT.design_group_rates(y, g)
        d = WT.design_difference(est, "b", "a")
        assert d["value"] == pytest.approx(1 - 167 / 397)
        assert d["se"] is None and d["ci"] is None and d["pvalue"] is None
        assert "'b'" in d["reason"]
        t = WT.design_wald_test(est)
        assert t["pvalue"] is None and t["statistic"] is None and "'b'" in t["reason"]
        # What the refusal avoids: the exact test on the same table does not
        # reject at 0.05, where the zero variance had read p 1.26e-120.
        assert stats.fisher_exact([[3, 0], [167, 230]])[1] == pytest.approx(0.076, abs=1e-3)

    @pytest.mark.parametrize("n_b", [3, 40])
    @pytest.mark.parametrize("design", ["weights", "clusters"])
    def test_weights_and_clusters_do_not_make_it_exact(self, n_b, design):
        y, g = _small_constant_group(n_b)
        rng = np.random.default_rng(n_b)
        kw = (
            {"weights": rng.uniform(0.5, 2.0, len(y))}
            if design == "weights"
            else {"clusters": np.arange(len(y)) % 37}
        )
        est = WT.design_group_rates(y, g, **kw)
        assert est["groups"]["b"]["se"] is None
        assert WT.design_difference(est, "b", "a")["pvalue"] is None
        assert WT.design_wald_test(est)["pvalue"] is None

    @pytest.mark.parametrize("seed", [1, 2])
    def test_control_groups_that_vary_are_still_tested(self, seed):
        rng = np.random.default_rng(seed)
        y = np.r_[(rng.random(300) < 0.6), (rng.random(200) < 0.4)].astype(float)
        g = np.r_[["a"] * 300, ["b"] * 200]
        est = WT.design_group_rates(y, g)
        d = WT.design_difference(est, "b", "a")
        pa, pb = y[:300].mean(), y[300:].mean()
        var = (
            500 / 499 * (np.sum(((y[:300] - pa) / 300) ** 2) + np.sum(((y[300:] - pb) / 200) ** 2))
        )
        assert d["se"] == pytest.approx(math.sqrt(var), rel=1e-9)
        assert d["pvalue"] == pytest.approx(2 * stats.norm.sf(abs((pb - pa) / math.sqrt(var))))
        t = WT.design_wald_test(est, "a")
        assert t["pvalue"] == pytest.approx(d["pvalue"], rel=1e-9)

    def test_a_weighted_audit_with_one_constant_group_is_not_tested(self):
        from vfairness.preprocessing.bias_detection.statistical import (
            analyze_statistical_disparities,
        )

        rng = np.random.default_rng(3)
        ya = (rng.random(300) < 0.4).astype(int)
        df = pd.DataFrame(
            {
                "grp": ["A"] * 300 + ["B"] * 40,
                "approved": np.r_[ya, np.ones(40, dtype=int)],
                "w": rng.uniform(0.5, 2.0, 340),
            }
        )
        ledger: list = []
        _quiet(
            analyze_statistical_disparities,
            df,
            ["grp"],
            ["approved"],
            weight_column="w",
            test_ledger=ledger,
        )
        rows = [r for r in ledger if r.get("outcome") == "approved"]
        assert rows and rows[0]["status"] == "not_testable"
        assert "'B'" in rows[0]["reason"]


def _poststrat_frame(seed: int = 7, constant_c: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 400
    df = pd.DataFrame(
        {
            "grp": rng.choice(["a", "b", "c"], n, p=[0.475, 0.475, 0.05]),
            "age": rng.choice(["young", "old"], n),
        }
    )
    df["out"] = (rng.uniform(size=n) < 0.5).astype(int)
    if constant_c:
        df.loc[df.grp == "c", "out"] = 1
    return df


MARGINS = {"age": {"young": 0.3, "old": 0.7}}


class TestPoststratifiedConstantGroup:
    def test_a_constant_group_is_not_bootstrapped_to_a_point(self):
        df = _poststrat_frame()
        r = WT.poststratified_disparity(
            df, "out", "grp", MARGINS, n_bootstrap=200, favourable_value=1
        )
        assert r["status"] == "measured" and r["constant_groups"] == ["c"]
        # The population interval of c is Wilson at its Kish size under the
        # raked weights, recomputed here from rake's own weights.
        w = WT.rake(df, MARGINS)["weights"]
        wc = w[(df.grp == "c").to_numpy()]
        kish = wc.sum() ** 2 / (wc**2).sum()
        lo, _ = _wilson(kish, kish, Z95)  # a rate of 1 at n* = kish
        pop_c = r["population"]["groups"]["c"]
        assert pop_c["interval"][0] == pytest.approx(lo, rel=1e-9) and pop_c["interval"][1] == 1.0
        assert pop_c["interval"][0] < 0.95
        for side in ("sample", "population"):
            comp = {c["group"]: c for c in r[side]["comparisons"]}
            pairs = [c for c in comp.values() if "c" in (c["group"], c["reference_group"])]
            assert pairs and all(c["ci"] is None and "'c'" in c["reason"] for c in pairs)
        json.dumps(r, allow_nan=False)

    def test_two_constant_groups_get_no_gap_interval(self):
        df = _poststrat_frame()
        df = df[df.grp != "c"].copy()
        df["out"] = (df.grp == "b").astype(int)
        r = WT.poststratified_disparity(
            df, "out", "grp", MARGINS, n_bootstrap=200, favourable_value=1
        )
        assert r["constant_groups"] == ["a", "b"]
        for g, edge in (("a", 0), ("b", 1)):
            iv = r["population"]["groups"][g]["interval"]
            assert iv[1] - iv[0] > 0.0 and edge in iv
        for side in ("sample", "population"):
            (comp,) = r[side]["comparisons"]
            assert comp["ci"] is None and comp["reason"]

    def test_control_varying_groups_keep_their_bootstrap(self):
        df = _poststrat_frame(constant_c=False)
        r = WT.poststratified_disparity(
            df, "out", "grp", MARGINS, n_bootstrap=200, favourable_value=1
        )
        assert r["constant_groups"] == []
        for g, row in r["population"]["groups"].items():
            assert row["interval"][1] - row["interval"][0] > 0.0
        for side in ("sample", "population"):
            for c in r[side]["comparisons"]:
                assert c["ci"] is not None and c["reason"] is None


# ---------------------------------------------------------------------------
# rake: not converged is not raked; the stopping rule is read
# ---------------------------------------------------------------------------


class TestRake:
    def test_contradictory_margins_are_not_called_raked(self):
        df = pd.DataFrame({"a": ["x", "x", "y", "y"] * 25, "b": ["p", "p", "q", "q"] * 25})
        r = WT.rake(df, {"a": {"x": 0.5, "y": 0.5}, "b": {"p": 0.8, "q": 0.2}})
        assert r["status"] == "could_not_check" and r["converged"] is False
        assert r["weights"] is None and "did not converge" in r["reason"]
        assert r["max_margin_error"] == pytest.approx(0.3)
        df["out"] = [0, 1] * 50
        df["g"] = ["u", "v", "v", "u"] * 25
        p = WT.poststratified_disparity(
            df, "out", "g", {"a": {"x": 0.5, "y": 0.5}, "b": {"p": 0.8, "q": 0.2}},
            favourable_value=1, n_bootstrap=100,
        )  # fmt: skip
        assert p["status"] == "could_not_check" and "did not converge" in p["reason"]

    @pytest.mark.parametrize(
        "kw",
        [
            {"max_iter": 0},
            {"max_iter": True},
            {"max_iter": 2.5},
            {"tol": float("nan")},
            {"tol": 0.0},
            {"tol": -1e-8},
            {"tol": "1e-8"},
        ],  # fmt: skip
    )
    def test_an_unreadable_stopping_rule_is_refused(self, kw):
        df = pd.DataFrame({"age": ["y", "o"] * 50})
        with pytest.raises(ConfigurationError):
            WT.rake(df, {"age": {"y": 0.3, "o": 0.7}}, **kw)

    def test_control_healthy_margins_rake(self):
        df = pd.DataFrame({"age": ["y", "o", "o"] * 40})
        r = WT.rake(df, {"age": {"y": 0.5, "o": 0.5}}, max_iter=5)
        assert r["status"] == "raked" and r["converged"] is True
        w = r["weights"]
        assert w[df.age == "y"].sum() / w.sum() == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# robustness.comprehensive_fairness_test: an unknown metric is refused
# ---------------------------------------------------------------------------


def _binary_frame(seed=0, n=200):
    rng = np.random.default_rng(seed)
    return (
        rng.integers(0, 2, n),
        rng.integers(0, 2, n),
        np.array(["A"] * (n // 2) + ["B"] * (n // 2)),
    )


class TestComprehensiveUnknownMetric:
    @pytest.mark.parametrize(
        "metrics", [["demographic_parity", "equalized_odds"], ["bogus"], ["Demographic_Parity"]]
    )
    def test_an_unknown_metric_is_refused_by_name(self, metrics):
        yt, yp, a = _binary_frame()
        with pytest.raises(ConfigurationError, match="not metrics this test runs"):
            RB.comprehensive_fairness_test(yt, yp, a, metrics=metrics, n_permutations=99)

    def test_control_known_metrics_are_all_tested(self):
        yt, yp, a = _binary_frame()
        r = _quiet(
            RB.comprehensive_fairness_test,
            yt, yp, a, metrics=["demographic_parity", "equal_opportunity"],
            n_permutations=199, random_state=0,
        )  # fmt: skip
        assert sorted(r["metric_tests"]) == ["demographic_parity", "equal_opportunity"]
        assert r["n_tests"] + r["n_not_assessable"] == 2


# ---------------------------------------------------------------------------
# robustness.contingency_test: columns read by value, missing rows counted
# ---------------------------------------------------------------------------


def _contingency_data(seed=1):
    rng = np.random.default_rng(seed)
    yp = np.r_[(rng.uniform(size=100) < 0.6), (rng.uniform(size=100) < 0.3)].astype(int)
    s = np.array([0.0] * 100 + [1.0] * 100)
    return yp, s


def _chi2_p(yp, s):
    tab = np.array([[np.sum((yp == v) & (s == g)) for g in np.unique(s)] for v in (0, 1)])
    return stats.chi2_contingency(tab)[1], tab


class TestContingencyReading:
    def test_a_missing_group_label_leaves_its_rows_out_not_the_test(self):
        yp, s = _contingency_data()
        s_nan = s.copy()
        holes = [3, 13, 23, 33, 43, 103, 113, 123, 133, 143]
        s_nan[holes] = np.nan
        with pytest.warns(UserWarning, match="10 row"):
            r = RB.contingency_test(yp, s_nan)
        keep = ~np.isnan(s_nan)
        p, tab = _chi2_p(yp[keep], s[keep])
        assert r.test_used == "chi_square" and r.p_value == pytest.approx(p)
        assert r.contingency_table.tolist() == tab.tolist() and r.n_rows_dropped == 10
        assert r.to_dict()["n_rows_dropped"] == 10

    def test_a_none_group_label_is_a_missing_row_not_a_type_error(self):
        yp, s = _contingency_data()
        so = np.where(s == 0.0, "A", "B").astype(object)
        so[5] = None
        r = _quiet(RB.contingency_test, yp, so)
        keep = np.arange(200) != 5
        assert r.n_rows_dropped == 1 and r.p_value == pytest.approx(_chi2_p(yp[keep], s[keep])[0])

    @pytest.mark.parametrize("cast", [lambda v: v.astype(str), lambda v: v.astype(bool)])
    def test_text_and_boolean_predictions_read_as_numbers(self, cast):
        yp, s = _contingency_data()
        r = RB.contingency_test(cast(yp), s)
        assert r.test_used == "chi_square" and r.p_value == pytest.approx(_chi2_p(yp, s)[0])
        assert r.n_rows_dropped == 0

    def test_missing_predictions_are_counted(self):
        yp, s = _contingency_data()
        ypn = yp.astype(float)
        ypn[:60] = np.nan
        with pytest.warns(UserWarning, match="60 row"):
            r = RB.contingency_test(ypn, s)
        assert int(r.contingency_table.sum()) == 140 and r.n_rows_dropped == 60
        assert r.p_value == pytest.approx(_chi2_p(yp[60:], s[60:])[0])
        json.dumps(r.to_dict(), allow_nan=False)

    @pytest.mark.parametrize("bad", [2, 0.7, "maybe"])
    def test_a_third_code_or_a_score_is_refused(self, bad):
        yp, s = _contingency_data()
        ypb = yp.astype(object)
        ypb[:20] = bad
        r = _quiet(RB.contingency_test, ypb, s)
        assert r.test_used == "none" and r.significant_at_05 is None
        assert "not a 0 or 1" in r.design_note and math.isnan(r.p_value)

    def test_control_clean_columns_count_every_row(self):
        yp, s = _contingency_data()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = RB.contingency_test(yp, s)
        assert r.n_rows_dropped == 0 and int(r.contingency_table.sum()) == 200
        assert r.p_value == pytest.approx(_chi2_p(yp, s)[0]) and r.significant_at_05 is True


# ---------------------------------------------------------------------------
# root_cause.disparity_root_cause: counts of at least 1
# ---------------------------------------------------------------------------


def _root_frame():
    rng = np.random.default_rng(62)
    n = 600
    g = np.where(np.arange(n) < n // 2, "A", "B")
    x1 = rng.normal(size=n)
    y = (x1 + rng.normal(size=n) > 0).astype(int)
    y = np.where((g == "B") & (rng.uniform(size=n) < 0.2), 1 - y, y)
    return pd.DataFrame({"x1": x1, "group": g, "y": y})


def _root(df, **kw):
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    from vfairness.evaluation.vfairness_metrics.root_cause import disparity_root_cause

    return _quiet(
        disparity_root_cause,
        df,
        label="y",
        protected_attribute="group",
        estimator=LogisticRegression(),
        flexible_estimator=DecisionTreeClassifier(max_depth=4, random_state=0),
        reference_group="A",
        random_state=0,
        **kw,
    )


class TestRootCauseCounts:
    @pytest.mark.parametrize(
        "kw",
        [
            {"n_seeds": 0},
            {"n_seeds": -1},
            {"n_seeds": 1.5},
            {"n_seeds": True},
            {"min_group_size": 0},
            {"min_group_size": 2.5},
            {"min_group_size": float("nan")},
        ],  # fmt: skip
    )
    def test_a_count_below_one_is_refused(self, kw):
        with pytest.raises(ValueError, match="at least 1"):
            _root(_root_frame(), n_bootstrap=20, **kw)

    def test_control_one_seed_is_measured_and_strict(self):
        r = _root(_root_frame(), n_bootstrap=20, n_seeds=1, min_group_size=30.0)
        assert r["status"] == "measured"
        c = r["comparisons"][0]
        assert math.isfinite(c["gap"]["value"]) and "nan" not in c["plain"]
        json.dumps(r, allow_nan=False, default=str)


# ---------------------------------------------------------------------------
# small_groups: a declared value needs a two-valued outcome; Decimal counts
# ---------------------------------------------------------------------------


def _cells_frame(seed=4, n=600):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"s": rng.choice(["a", "b"], n), "r": rng.choice(["x", "y", "z"], n)}), rng


class TestIntersectionCellCounts:
    @pytest.mark.parametrize("kind", ["scores", "three_codes", "three_words"])
    def test_a_declared_value_on_a_many_valued_outcome_is_refused(self, kind):
        df, rng = _cells_frame()
        if kind == "scores":
            o = rng.uniform(size=len(df))
            o[:6] = 1.0
            fav = 1
        elif kind == "three_codes":
            o, fav = rng.integers(0, 3, len(df)), 1
        else:
            o, fav = rng.choice(["approved", "denied", "pending"], len(df)), "approved"
        df["o"] = o
        r = SG.intersection_cell_counts(df, "o", ["s", "r"], favourable_value=fav)
        assert r["status"] == "could_not_check" and r["cells"] == []
        assert "distinct values" in r["reason"]

    def test_an_attribute_missing_on_every_row_is_not_measured(self):
        df, rng = _cells_frame()
        df["o"] = rng.integers(0, 2, len(df))
        df["empty"] = np.nan
        r = SG.intersection_cell_counts(df, "o", ["empty"], favourable_value=1)
        assert r["status"] == "could_not_check" and r["n_rows_dropped"] == len(df)
        assert r["reason"] and r["cells"] == []

    @pytest.mark.parametrize(
        "values,fav",
        [([0, 1], 1), (["denied", "approved"], "approved"), ([0, 1, "1", 1.0, True], 1)],
    )
    def test_control_a_two_valued_outcome_is_counted(self, values, fav):
        df, rng = _cells_frame()
        df["o"] = pd.Series(rng.choice(np.array(values, dtype=object), len(df)), dtype=object)
        r = SG.intersection_cell_counts(df, "o", ["s", "r"], favourable_value=fav)
        assert r["status"] == "measured"
        hit = df["o"].map(lambda v: str(v) in (str(fav), "1.0", "True") if fav == 1 else v == fav)
        for c in r["cells"]:
            m = np.ones(len(df), dtype=bool)
            for a, v in c["levels"].items():
                m &= (df[a] == v).to_numpy()
            assert c["n"] == int(m.sum()) and c["events"] == int(hit[m].sum())


class TestPooledDecimalCounts:
    @pytest.mark.parametrize("events,n", [(Decimal("2.5"), 10), (Decimal("9.9"), Decimal("10.9")),
                                          (3, Decimal("10.5"))])  # fmt: skip
    def test_a_fractional_decimal_is_not_truncated(self, events, n):
        with pytest.raises(ConfigurationError, match="not a whole number"):
            SG.pooled_group_rates({"a": (events, n), "b": (5, 20), "c": (1, 8)})

    def test_a_frame_of_decimal_tallies_is_refused_too(self):
        frame = pd.DataFrame(
            {"cell": ["a", "b", "c"], "events": [Decimal("2.5"), 5, 1], "n": [10, 20, 8]}
        )
        with pytest.raises(ConfigurationError, match="not a whole number"):
            SG.pooled_group_rates(frame)

    def test_control_whole_decimals_are_counts(self):
        r = SG.pooled_group_rates({"a": (Decimal("3"), Decimal("10.0")), "b": (5, 20), "c": (1, 8)})
        assert r["status"] == "measured"
        a = next(c for c in r["cells"] if c["cell"] == "a")
        assert (a["events"], a["n"]) == (3, 10) and type(a["events"]) is int
        assert a["raw_rate"] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# stratified: an honest pooled interval, read on the CMH footing
# ---------------------------------------------------------------------------


def _newcombe(k1, n1, k0, n0, z=Z95):
    l1, u1 = _wilson(k1, n1, z)
    l0, u0 = _wilson(k0, n0, z)
    if k1 == n1:
        u1 = 1.0
    if k0 == 0:
        l0 = 0.0
    d = k1 / n1 - k0 / n0
    return d - math.sqrt((k1 / n1 - l1) ** 2 + (u0 - k0 / n0) ** 2), d + math.sqrt(
        (u1 - k1 / n1) ** 2 + (k0 / n0 - l0) ** 2
    )


class TestStratifiedPooledInterval:
    def test_rates_of_0_and_1_do_not_collapse_the_interval(self):
        r = _quiet(
            ST.stratified_disparity, [1, 1, 0, 0], ["F", "F", "M", "M"], ["a"] * 4,
            focal="F", reference="M",
        )  # fmt: skip
        lo, hi = _newcombe(2, 2, 0, 2)
        ci = r["pooled"]["difference"]["ci"]
        assert ci == pytest.approx([lo, hi]) and ci[1] - ci[0] > 0.5
        assert r["shortfall"]["pooled"]["ci"] == pytest.approx([-2 * hi, -2 * lo])
        assert r["shortfall"]["stratified"]["ci"] is None and r["shortfall"]["stratified"]["reason"]
        # One stratum: the pooled test IS the CMH test, so the reading cannot
        # say the strata account for a gap.
        assert r["tests"]["pooled"]["pvalue"] == pytest.approx(r["tests"]["cmh"]["pvalue"])
        assert "account for it" not in r["reversal"]["reading"]
        assert "account for it" not in r["reading"]

    @pytest.mark.parametrize("seed", [3, 4])
    def test_control_a_real_pooled_gap_is_still_shown(self, seed):
        rng = np.random.default_rng(seed)
        n = 2000
        g = rng.choice(["F", "M"], n)
        s = rng.choice(["s1", "s2", "s3"], n)
        y = (rng.random(n) < np.where(g == "F", 0.3, 0.5)).astype(int)
        r = _quiet(ST.stratified_disparity, y, g, s, focal="F", reference="M")
        k1, n1 = int(y[g == "F"].sum()), int((g == "F").sum())
        k0, n0 = int(y[g == "M"].sum()), int((g == "M").sum())
        assert r["pooled"]["difference"]["ci"] == pytest.approx(list(_newcombe(k1, n1, k0, n0)))
        assert r["status"] == "found" and r["tests"]["pooled"]["pvalue"] < 1e-6
        assert r["shortfall"]["stratified"]["ci"] is not None
        assert r["reversal"]["reading"] == (
            "the pooled and the stratified readings do not contradict each other"
        )

    def test_a_favourable_value_that_never_occurs_is_named(self):
        r = _quiet(
            ST.stratified_disparity, ["yes", "no"] * 20, ["F"] * 20 + ["M"] * 20,
            ["a", "b"] * 20, focal="F", reference="M",
        )  # fmt: skip
        assert r["status"] == "could_not_check" and "does not occur" in r["reason"]
        ok = _quiet(
            ST.stratified_disparity, ["yes", "no"] * 20, ["F"] * 20 + ["M"] * 20,
            ["a", "b"] * 20, focal="F", reference="M", favourable="yes",
        )  # fmt: skip
        assert "does not occur" not in str(ok.get("reason"))


def _screen_frame(seed=5, n=400):
    rng = np.random.default_rng(seed)
    g = rng.choice(["F", "M"], n)
    return pd.DataFrame(
        {
            "dec": (rng.uniform(size=n) < np.where(g == "F", 0.4, 0.5)).astype(int),
            "g": g,
            "dept": rng.choice(["d1", "d2", "d3"], n),
            "region": rng.choice(["n", "s"], n),
            "site": g,
        }
    )


class TestScreenThreeStates:
    def test_an_unchecked_candidate_makes_the_screen_could_not_check(self):
        r = ST.stratified_disparity_screen(
            _screen_frame(), "dec", "g", ["dept", "site"], focal="F", reference="M"
        )
        assert r["status"] == "could_not_check" and r["not_checked"] == ["site"]
        assert "site" in r["reason"] and r["family_size"] == 1 and r["available"] is True

    @pytest.mark.parametrize("cands", [["site"], []])
    def test_nothing_checked_says_why(self, cands):
        r = ST.stratified_disparity_screen(
            _screen_frame(), "dec", "g", cands, focal="F", reference="M"
        )
        assert r["status"] == "could_not_check" and r["reason"]

    def test_control_every_candidate_read_is_not_shown(self):
        r = ST.stratified_disparity_screen(
            _screen_frame(), "dec", "g", ["dept", "region"], focal="F", reference="M"
        )
        assert r["status"] == "not_shown" and r["reason"] is None and r["not_checked"] == []

    def test_control_a_reversal_stands_beside_an_unchecked_candidate(self):
        rng = np.random.default_rng(7)
        n = 10000
        k = rng.integers(0, 4, n)
        b = rng.random(n) < np.array([0.1, 0.2, 0.8, 0.9])[k]
        y = (rng.random(n) < np.array([0.7, 0.5, 0.3, 0.15])[k] + np.where(b, 0.06, 0.0)).astype(
            int
        )
        grp = np.where(b, "B", "A")
        df = pd.DataFrame({"selected": y, "group": grp, "department": k, "site": grp})
        r = ST.stratified_disparity_screen(
            df, "selected", "group", ["department", "site"], focal="B", reference="A"
        )
        assert r["status"] == "found" and r["reversals"] == ["department"]
        assert r["not_checked"] == ["site"]


# ---------------------------------------------------------------------------
# robustness: sensitivity_analysis and subgroup_robustness_audit settings
# ---------------------------------------------------------------------------


def _dp(p, s):
    return abs(p[s == "A"].mean() - p[s == "B"].mean())


class TestSensitivitySettings:
    @pytest.mark.parametrize("thr", [float("nan"), float("inf"), 0.0, -0.1, "0.1", None])
    def test_a_threshold_that_cannot_be_read_is_refused(self, thr):
        yp, _, a = _binary_frame(2)
        with pytest.raises(ConfigurationError, match="robustness_threshold"):
            RB.sensitivity_analysis(yp, a, _dp, robustness_threshold=thr, n_iterations=5)

    @pytest.mark.parametrize("rate", [float("nan"), 1.5, -0.1])
    def test_a_rate_that_cannot_be_read_is_refused(self, rate):
        yp, _, a = _binary_frame(2)
        with pytest.raises(ConfigurationError, match="perturbation_rate"):
            RB.sensitivity_analysis(yp, a, _dp, perturbation_rate=rate, n_iterations=5)

    def test_control_a_finite_threshold_is_graded(self):
        yp, _, a = _binary_frame(2)
        r = _quiet(
            RB.sensitivity_analysis, yp, a, _dp, robustness_threshold=0.5,
            n_iterations=20, random_state=0,
        )  # fmt: skip
        rel = r.max_deviation / abs(r.original_metric)
        assert bool(r.is_robust) is bool(rel <= 0.5)
        assert r.robustness_score == pytest.approx(max(0.0, 1 - rel / 0.5))


class TestSubgroupAuditMetric:
    @pytest.mark.parametrize("metric", ["tpr", "fpr", "error_rate"])
    def test_a_label_metric_without_labels_is_refused(self, metric):
        yt, yp, a = _binary_frame(3, 400)
        with pytest.raises(ConfigurationError, match="y_true"):
            RB.subgroup_robustness_audit(yp, {"g": a}, metric=metric)

    @pytest.mark.parametrize("metric", ["bogus", "TPR", ""])
    def test_an_unknown_metric_is_refused(self, metric):
        yt, yp, a = _binary_frame(3, 400)
        with pytest.raises(ConfigurationError, match="not one of"):
            RB.subgroup_robustness_audit(yp, {"g": a}, y_true=yt, metric=metric)

    @pytest.mark.parametrize("thr", [float("nan"), -0.1, "0.1"])
    def test_an_unreadable_threshold_is_refused(self, thr):
        yt, yp, a = _binary_frame(3, 400)
        with pytest.raises(ConfigurationError, match="disparity_threshold"):
            RB.subgroup_robustness_audit(yp, {"g": a}, disparity_threshold=thr)

    def test_control_tpr_with_labels_measures_tpr(self):
        yt, yp, a = _binary_frame(3, 400)
        r = _quiet(RB.subgroup_robustness_audit, yp, {"g": a}, y_true=yt, metric="tpr")
        for grp in ("A", "B"):
            m = (a == grp) & (yt == 1)
            assert r.subgroup_metrics[grp]["rate"] == pytest.approx(yp[m].mean())


# ---------------------------------------------------------------------------
# visualization: the level on the axis, and an empty CI file says so
# ---------------------------------------------------------------------------


def _ci_report(levels):
    entries = {}
    for name, level in zip(["demographic_parity_difference", "equalized_odds_difference"], levels):
        e = {"point_estimate": 0.09, "lower_bound": 0.05, "upper_bound": 0.13}
        if level is not None:
            e["confidence_level"] = level
        entries[name] = e
    return {
        "metrics_with_ci": entries,
        "thresholds_used": {
            "demographic_parity_difference": 0.1,
            "equalized_odds_difference": 0.1,
        },
    }


class TestCiLevelLabel:
    @pytest.mark.parametrize(
        "levels,label",
        [
            ((0.5, 0.5), "Metric Value (50% CI)"),
            ((0.9, 0.9), "Metric Value (90% CI)"),
            ((0.95, 0.95), "Metric Value (95% CI)"),
            ((0.9, 0.95), "Metric Value (CI, level differs by metric)"),
            ((0.95, None), "Metric Value (CI, level not stated)"),
        ],
    )
    def test_the_axis_names_the_level_the_entries_carry(self, levels, label):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from vfairness.evaluation.vfairness_metrics import visualization as VZ

        ax = _quiet(VZ.plot_confidence_intervals, _ci_report(levels))
        try:
            assert ax.get_xlabel() == label
            legend = [t.get_text() for t in ax.get_legend().get_texts()]
            assert not any("significant" in t for t in legend)
        finally:
            plt.close("all")

    def test_the_dashboard_panel_names_it_too(self):
        pytest.importorskip("plotly")
        from plotly.subplots import make_subplots

        from vfairness.evaluation.vfairness_metrics import visualization as VZ

        fig = make_subplots(rows=1, cols=1)
        _quiet(VZ._add_ci_panel, fig, _ci_report((0.5, 0.5)), VZ._get_palette("academic"), 1, 1)
        assert fig.layout.xaxis.title.text == "Metric Value (50% CI)"


class TestEmptyCiFile:
    def _report(self, ci):
        rng = np.random.default_rng(8)
        n = 300
        g = rng.choice(["A", "B"], n)
        yt = rng.integers(0, 2, n)
        yp = (rng.uniform(size=n) < np.where(g == "A", 0.55, 0.47)).astype(int)
        from vfairness import FairnessAnalyzer

        rep = _quiet(
            FairnessAnalyzer(yt, yp, g).get_report,
            include_ci=True, confidence_level=0.9, n_bootstrap=200, random_state=0,
        )  # fmt: skip
        if not ci:
            rep = dict(rep, metrics_with_ci={})
        return rep

    @pytest.mark.parametrize("ci", [False, True])
    def test_the_saved_ci_file_carries_its_state(self, ci, tmp_path):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        from vfairness.evaluation.vfairness_metrics import visualization as VZ

        files = _quiet(
            VZ.save_fairness_plots, self._report(ci), output_dir=str(tmp_path), format="svg"
        )
        (path,) = [f for f in files if "confidence_intervals" in f]
        text = open(path, encoding="utf-8").read()
        if ci:
            assert "NOT ASSESSABLE" not in text and "90% CI" in text
        else:
            assert "NOT ASSESSABLE" in text and "no interval could be computed" in text
