"""G-20: stratified analysis with a homogeneity test and a Simpson reversal flag.

Reference parity on the Berkeley admissions table (Bickel, Hammel and
O'Connell 1975), whose Mantel-Haenszel and Breslow-Day figures are published
in many textbooks and reproduced by R's ``mantelhaen.test`` (common odds
ratio men over women 0.9047, uncorrected CMH 1.5246, Breslow-Day 18.83 on
5 df); planted frames for the reversal kinds.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from vfairness.evaluation.vfairness_metrics.stratified import (  # noqa: E402
    correct_across,
    stratified_disparity,
    stratified_disparity_screen,
    stratum_labels,
)

BERKELEY = [
    ("A", 512, 313, 89, 19),
    ("B", 353, 207, 17, 8),
    ("C", 120, 205, 202, 391),
    ("D", 138, 279, 131, 244),
    ("E", 53, 138, 94, 299),
    ("F", 22, 351, 24, 317),
]


def _berkeley():
    y, g, s = [], [], []
    for dept, ma, mr, fa, fr in BERKELEY:
        for sex, adm, rej in (("M", ma, mr), ("F", fa, fr)):
            y += [1] * adm + [0] * rej
            g += [sex] * (adm + rej)
            s += [dept] * (adm + rej)
    return np.array(y), np.array(g), np.array(s)


def _simpson(n, shares, delta, seed):
    rng = np.random.default_rng(seed)
    base = np.array([0.7, 0.5, 0.3, 0.15])
    k = rng.integers(0, 4, n)
    b = rng.random(n) < np.asarray(shares)[k]
    d = np.asarray(delta, dtype=float)
    d = d[k] if d.ndim else np.full(n, float(d))
    y = (rng.random(n) < base[k] + np.where(b, d, 0.0)).astype(int)
    return pd.DataFrame(
        {
            "selected": y,
            "group": np.where(b, "B", "A"),
            "department": k,
            "noise": rng.normal(size=n),
        }
    )


class TestBerkeley:
    def test_published_mantel_haenszel_and_breslow_day_figures(self):
        y, g, s = _berkeley()
        res = stratified_disparity(y, g, s, focal="F", reference="M")
        assert res["stratified"]["odds_ratio"]["value"] == pytest.approx(1 / 0.9047, abs=1e-3)
        assert res["tests"]["cmh"]["statistic"] == pytest.approx(1.5246, abs=1e-3)
        assert res["tests"]["homogeneity"]["statistic"] == pytest.approx(18.83, abs=0.01)
        assert res["tests"]["homogeneity"]["df"] == 5

    def test_the_pooled_gap_against_women_is_not_shown_within_departments(self):
        y, g, s = _berkeley()
        res = stratified_disparity(y, g, s, focal="F", reference="M")
        assert res["pooled"]["difference"]["ci"][1] < 0
        assert res["status"] == "not_shown"
        assert res["reversal"]["flag"] is False
        assert "not shown within strata" in res["reversal"]["reading"]
        assert res["shortfall"]["pooled"]["value"] > 0 > res["shortfall"]["stratified"]["value"]
        assert res["caveat"]

    def test_differing_odds_ratios_are_read_out_in_words(self):
        y, g, s = _berkeley()
        res = stratified_disparity(y, g, s, focal="F", reference="M")
        assert "not the same in every stratum" in res["reading"]


class TestSingleStratum:
    def test_mantel_haenszel_reduces_to_the_crude_reading(self):
        rng = np.random.default_rng(0)
        n = 3000
        g = np.where(rng.random(n) < 0.4, "B", "A")
        y = (rng.random(n) < np.where(g == "B", 0.3, 0.45)).astype(int)
        res = stratified_disparity(y, g, np.zeros(n), focal="B", reference="A")
        crude, mh = res["pooled"], res["stratified"]
        assert mh["risk_difference"]["value"] == pytest.approx(crude["difference"]["value"])
        # The pooled difference carries a Newcombe interval since the G2-03 fix,
        # and the Mantel-Haenszel difference its stratified form since the G2-R
        # fix (2026-12-01), which over one stratum is the same interval. Written
        # out here from the two groups' Wilson limits.
        p1, p0 = y[g == "B"].mean(), y[g == "A"].mean()
        n1, n0 = (g == "B").sum(), (g == "A").sum()
        z = 1.959963984540054

        def wilson(p, n):
            c = (p + z * z / (2 * n)) / (1 + z * z / n)
            h = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
            return c - h, c + h

        l1, u1 = wilson(p1, n1)
        l0, u0 = wilson(p0, n0)
        newcombe = [
            p1 - p0 - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2),
            p1 - p0 + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2),
        ]
        for i in (0, 1):
            assert mh["risk_difference"]["ci"][i] == pytest.approx(newcombe[i])
            assert mh["risk_difference"]["ci"][i] == pytest.approx(crude["difference"]["ci"][i])
            assert mh["risk_ratio"]["ci"][i] == pytest.approx(crude["ratio"]["ci"][i])
        # The pooled test is the CMH test of the one table.
        assert res["tests"]["pooled"]["pvalue"] == pytest.approx(res["tests"]["cmh"]["pvalue"])


class TestReversal:
    def test_a_simpson_reversal_is_flagged(self):
        df = _simpson(10000, [0.1, 0.2, 0.8, 0.9], 0.06, seed=1)
        res = stratified_disparity(
            df["selected"], df["group"], df["department"], focal="B", reference="A"
        )
        assert (
            res["pooled"]["difference"]["value"] < 0 < res["stratified"]["risk_difference"]["value"]
        )
        assert res["reversal"] == {
            "flag": True,
            "kind": "sign_reversal",
            "estimates_reverse": True,
            "within_strata_shown": True,
            "pooled_shown": True,
            "reading": res["reversal"]["reading"],
        }

    def test_a_gap_hidden_by_pooling_is_flagged(self):
        df = _simpson(20000, [0.61, 0.54, 0.46, 0.39], -0.07, seed=2)
        res = stratified_disparity(
            df["selected"], df["group"], df["department"], focal="B", reference="A"
        )
        assert res["reversal"]["kind"] == "masked_by_pooling"
        assert res["status"] == "found"
        assert res["shortfall"]["stratified"]["ci"][0] > 0

    def test_a_gap_the_strata_explain_is_not_flagged(self):
        df = _simpson(10000, [0.2, 0.35, 0.65, 0.8], 0.0, seed=3)
        res = stratified_disparity(
            df["selected"], df["group"], df["department"], focal="B", reference="A"
        )
        assert res["pooled"]["difference"]["ci"][1] < 0
        assert res["reversal"]["flag"] is False
        lo, hi = res["stratified"]["risk_difference"]["ci"]
        assert lo <= 0.0 <= hi

    def test_opposite_gaps_are_heterogeneous_not_a_reversal(self):
        df = _simpson(10000, [0.5] * 4, [-0.15, -0.15, 0.15, 0.15], seed=4)
        res = stratified_disparity(
            df["selected"], df["group"], df["department"], focal="B", reference="A"
        )
        assert res["tests"]["homogeneity"]["pvalue"] < 0.05
        assert res["reversal"]["flag"] is False


class TestDegenerate:
    def test_strata_without_both_groups_are_dropped_and_listed(self):
        df = _simpson(2000, [0.5] * 4, 0.0, seed=5)
        df.loc[df["department"] == 3, "group"] = "A"
        res = stratified_disparity(
            df["selected"], df["group"], df["department"], focal="B", reference="A"
        )
        assert res["strata_used"] == 3
        assert [d["stratum"] for d in res["strata_dropped"]] == ["3"]

    def test_no_stratum_with_both_groups_is_could_not_check(self):
        g = np.array(["A"] * 50 + ["B"] * 50)
        s = np.array(["x"] * 50 + ["y"] * 50)
        res = stratified_disparity(np.ones(100), g, s, focal="B", reference="A")
        assert res["status"] == "could_not_check" and res["available"] is False
        assert res["pooled"]["rate_focal"] == pytest.approx(1.0)

    def test_a_missing_group_is_could_not_check(self):
        res = stratified_disparity([1, 0, 1], ["A", "A", "A"], [1, 1, 2], focal="B", reference="A")
        assert res["status"] == "could_not_check"

    def test_rows_with_no_stratum_are_dropped_and_counted(self):
        df = _simpson(2000, [0.5] * 4, 0.0, seed=6)
        strata = df["department"].astype(object)
        strata.iloc[:7] = None
        res = stratified_disparity(df["selected"], df["group"], strata, focal="B", reference="A")
        assert res["n_dropped"] == 7

    def test_focal_and_reference_must_differ(self):
        with pytest.raises(ValueError):
            stratified_disparity([1, 0], ["A", "B"], [1, 1], focal="A", reference="A")

    def test_without_statsmodels_it_says_so(self, monkeypatch):
        monkeypatch.setitem(
            stratified_disparity.__globals__, "statsmodels_available", lambda: False
        )
        res = stratified_disparity([1, 0], ["A", "B"], [1, 1], focal="B", reference="A")
        assert res["available"] is False and "vfairness[stats]" in res["reason"]


class TestScreen:
    def test_only_the_real_stratifier_carries_the_reversal(self):
        df = _simpson(10000, [0.1, 0.2, 0.8, 0.9], 0.06, seed=7)
        res = stratified_disparity_screen(
            df, "selected", "group", ["department", "noise"], focal="B", reference="A"
        )
        assert res["reversals"] == ["department"]
        by = {c["stratifier"]: c for c in res["candidates"]}
        assert by["noise"]["strata_basis"].startswith("cut into")
        assert by["department"]["tests"]["cmh"]["family_size"] == 2

    def test_a_reversal_is_read_against_the_corrected_p_value(self):
        # A CMH p-value just under alpha alone, above it once corrected.
        df = _simpson(10000, [0.1, 0.2, 0.8, 0.9], 0.06, seed=7)
        r = stratified_disparity(
            df["selected"], df["group"], df["department"], focal="B", reference="A"
        )
        fake = [dict(r, tests={k: dict(v) for k, v in r["tests"].items()}) for _ in range(3)]
        for f in fake:
            f["tests"]["cmh"]["pvalue"] = 0.04
        read = correct_across(fake, correction="bonferroni")
        assert all(x["tests"]["cmh"]["adjusted_pvalue"] == pytest.approx(0.12) for x in read)
        assert not any(x["reversal"]["flag"] for x in read)

    def test_bad_input_raises(self):
        df = _simpson(200, [0.5] * 4, 0.0, seed=8)
        with pytest.raises(ValueError):
            stratified_disparity_screen(df, "selected", "group", ["nope"], focal="B", reference="A")
        with pytest.raises(ValueError):
            stratified_disparity_screen(
                df,
                "selected",
                "group",
                ["department"],
                focal="B",
                reference="A",
                correction="holm",
            )


def test_stratum_labels_bins_a_numeric_column_and_keeps_missing():
    v = pd.Series(np.r_[np.arange(100.0), np.nan])
    labels, how = stratum_labels(v)
    assert labels.nunique() == 5 and labels.isna().sum() == 1
    assert "quantile" in how
    labels2, how2 = stratum_labels(pd.Series(["a", "b", None]))
    assert how2 == "by value" and labels2.isna().sum() == 1


class TestFullAudit:
    def test_declared_factors_run_the_stratified_reading(self):
        from vfairness.preprocessing.bias_detection import BiasDetector

        df = _simpson(10000, [0.1, 0.2, 0.8, 0.9], 0.06, seed=9)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = BiasDetector(
                df, ["group"], prediction_column="selected", legitimate_factors=["department"]
            ).full_audit()
        st = rep.stratified
        assert st["status"] == "measured"
        assert st["attributes"]["group"]["reference_group"] == "A"
        assert st["reversals"] == [
            {
                "attribute": "group",
                "focal_group": "B",
                "factor": "department",
                "kind": "sign_reversal",
            }
        ]
        assert "stratified" in rep.modules_run
        assert rep.to_dict()["stratified"]["family_size"] == 1

    def test_without_factors_it_does_not_run_and_says_why(self):
        from vfairness.preprocessing.bias_detection import BiasDetector

        df = _simpson(2000, [0.5] * 4, 0.0, seed=10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = BiasDetector(df, ["group"], prediction_column="selected").full_audit()
        assert rep.stratified["status"] == "not_run"
        assert "legitimate_factors" in rep.stratified["reason"]
