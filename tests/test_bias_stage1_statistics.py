"""Bias detection stage 1: favourable outcome, test ledger, one family, test choice.

Gap IDs from the research page's improvement options:

* G-57: the favourable outcome is an argument (``favourable_values``,
  ``higher_is_favourable``), one favourable-label list, and the coding helper
  Pulse and the detector share. Before, an adverse outcome coded 1 (a default)
  named the harmed group as privileged, and a continuous outcome's higher-mean
  group was always called privileged.
* G-55: every comparison is recorded in a test ledger; a test that raises is
  a not-testable result with a reason, never a silent absence.
* G-03: adjusted p-values are kept with the method and family size, an
  unknown correction raises, significance follows the caller's alpha,
  ``BiasDetector.config`` is read, and intervals are Newcombe / Katz / Wilson
  / bootstrap.
* G-05: Welch's t-test, the two-proportion z-test for 2x2, Lancaster mid-p
  Fisher for sparse 2x2, a Monte Carlo p-value for sparse larger tables,
  bias-corrected Cramer's V and differences against a stated reference group.
* G-58: the module docstrings say what the code does.

Each pin was run against origin/main before the change and failed there; the
controls passed on both.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.stats import hypergeom

from vfairness import _favourable
from vfairness.evaluation.vfairness_metrics._statistics import (
    benjamini_hochberg_correction,
    newcombe_difference_ci,
)
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import BiasDetector
from vfairness.preprocessing.bias_detection import detector as detector_module
from vfairness.preprocessing.bias_detection import statistical as S


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _caught(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(x.message) for x in w]


def _rate_frame(n_a: int, k_a: int, n_b: int, k_b: int, col: str = "y") -> pd.DataFrame:
    """Exact counts: group a has k_a ones in n_a rows, group b k_b in n_b."""
    return pd.DataFrame(
        {
            "g": ["a"] * n_a + ["b"] * n_b,
            col: [1] * k_a + [0] * (n_a - k_a) + [1] * k_b + [0] * (n_b - k_b),
        }
    )


# ---------------------------------------------------------------------------
# G-57: the favourable outcome is an argument
# ---------------------------------------------------------------------------


def test_a_declared_adverse_outcome_names_the_harmed_group():
    """Group a defaults 30% of the time, b 10%: a is the harmed group.

    Before: the detector read 1 (a default) as the favourable outcome and named
    a PRIVILEGED; it had no way to be told otherwise.
    """
    df = _rate_frame(300, 90, 300, 30, col="default")
    det = BiasDetector(df, ["g"], outcome_column="default", favourable_values={"default": 0})
    found = [d for d in _quiet(det.analyze_disparities) if d.feature == "default"]
    assert len(found) == 1
    r = found[0]
    assert r.privileged_group == "b"
    assert r.disadvantaged_group == "a"
    assert r.direction_basis == "declared"
    assert r.positive_class_used == "0"


def test_an_undeclared_zero_one_outcome_says_the_direction_was_assumed():
    df = _rate_frame(300, 90, 300, 30, col="approved")
    det = BiasDetector(df, ["g"], outcome_column="approved")
    r = [d for d in _quiet(det.analyze_disparities) if d.feature == "approved"][0]
    assert r.direction_basis == "assumed: 1 is favourable"
    assert r.privileged_group == "a"


def test_a_declared_value_absent_from_the_labels_withholds_the_direction():
    df = _rate_frame(300, 90, 300, 30, col="approved")
    res, msgs = _caught(
        lambda: S.analyze_statistical_disparities(
            df, ["g"], ["approved"], [], favourable_values={"approved": "yes"}
        )
    )
    r = [d for d in res if d.feature == "approved"][0]
    assert r.privileged_group is None and r.disadvantaged_group is None
    assert r.direction_basis is None
    assert "'yes'" in (r.direction_not_determined_reason or "")


def test_a_continuous_outcome_names_no_privileged_group_without_a_declaration():
    """Before: the group with the higher mean was always called privileged,
    which inverts the finding for a risk score where lower is better."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "g": ["a"] * 200 + ["b"] * 200,
            "risk": np.r_[rng.normal(2.0, 1.0, 200), rng.normal(1.0, 1.0, 200)],
        }
    )
    plain = [
        d
        for d in _quiet(lambda: S.analyze_statistical_disparities(df, ["g"], ["risk"], []))
        if d.feature == "risk"
    ][0]
    assert plain.privileged_group is None
    assert "higher_is_favourable" in plain.direction_not_determined_reason

    declared = [
        d
        for d in _quiet(
            lambda: S.analyze_statistical_disparities(
                df, ["g"], ["risk"], [], higher_is_favourable={"risk": False}
            )
        )
        if d.feature == "risk"
    ][0]
    assert declared.privileged_group == "b"  # lower risk is favourable
    assert declared.disadvantaged_group == "a"
    assert declared.direction_basis == "declared"


def test_a_declared_favourable_class_turns_a_multi_class_outcome_into_a_rate():
    df = pd.DataFrame(
        {
            "g": ["a"] * 200 + ["b"] * 200,
            "decision": ["admit"] * 120
            + ["waitlist"] * 40
            + ["reject"] * 40
            + ["admit"] * 40
            + ["waitlist"] * 80
            + ["reject"] * 80,
        }
    )
    r = [
        d
        for d in _quiet(
            lambda: S.analyze_statistical_disparities(
                df, ["g"], ["decision"], [], favourable_values={"decision": "admit"}
            )
        )
        if d.feature == "decision"
    ][0]
    assert r.privileged_group == "a"
    assert r.direction_basis == "declared"
    assert r.group_statistics["a"]["positive_rate"] == pytest.approx(0.6, abs=1e-12)
    assert r.group_statistics["b"]["positive_rate"] == pytest.approx(0.2, abs=1e-12)


def test_one_favourable_word_list_serves_the_temporal_screen():
    """ "accepted" was favourable to the disparity test and UNREADABLE to the
    temporal screen, so every accepted row left the selection rate."""
    assert S._DECISION_TRUTHY is _favourable.FAVOURABLE_LABELS
    n = 200
    df = pd.DataFrame(
        {
            "app_date": ["2024-01-01"] * (n // 2) + ["2024-06-01"] * (n // 2),
            "g": ["m", "f"] * (n // 2),
            "decision": (["accepted"] * 50 + ["rejected"] * 50) * 2,
        }
    )
    out = _quiet(
        lambda: S.detect_temporal_drift(df, ["g"], time_column="app_date", prediction="decision")
    )
    assert out["nRowsWithUnreadablePrediction"] == 0
    entry = out["drift"][0]
    assert entry["selectionRateFirst"] == pytest.approx(0.5, abs=1e-12)


def test_pulse_and_the_detector_share_one_coding_helper():
    from vfairness.operations.pulse import orchestrator as o

    assert o._code_decision_column is _favourable.code_decision_column
    assert o._declared_favourable_value is _favourable.declared_favourable_value


class _Captured(BaseException):
    pass


def test_pulse_hands_the_detector_its_declaration_and_minimum_group_size(monkeypatch):
    """Pulse's bias stage built BiasDetector with defaults, so under
    positive_unfavorable its findings read 1 (the adverse flag) as favourable
    and disagreed with Pulse's own direction."""
    from vfairness.operations.pulse import orchestrator as o

    seen = {}

    class Spy(BiasDetector):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            raise _Captured()

    monkeypatch.setattr(detector_module, "BiasDetector", Spy)
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame(
        {
            "gender": rng.choice(["m", "f"], n),
            "prediction": rng.integers(0, 2, n),
            "income": rng.normal(0, 1, n),
        }
    )
    with pytest.raises(_Captured):
        _quiet(
            lambda: o.run_pulse(
                df,
                {
                    "source_kind": "predictive",
                    "protected_attributes": ["gender"],
                    "outcome_polarity": "positive_unfavorable",
                    "minGroupSize": 12,
                },
            )
        )
    assert seen["favourable_values"] == {"prediction": 0}
    assert seen["config"]["min_group_size"] == 12
    assert seen["config"]["correction_scope"] == "audit"


# ---------------------------------------------------------------------------
# G-55: the test ledger and the not-testable results
# ---------------------------------------------------------------------------


def test_a_test_that_raises_is_a_failed_ledger_row_not_a_silent_absence(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(S, "_test_continuous_disparity", boom)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"g": ["a", "b"] * 100, "score": rng.normal(0, 1, 200)})
    ledger: list = []
    _res, msgs = _caught(
        lambda: S.analyze_statistical_disparities(
            df, ["g"], ["score"], [], include_quality_analysis=False, test_ledger=ledger
        )
    )
    rows = [r for r in ledger if r["outcome"] == "score"]
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert "RuntimeError" in rows[0]["reason"]
    assert any("could not check" in m and "RuntimeError" in m for m in msgs)


def test_the_audit_report_carries_a_ledger_with_every_status_counted():
    df = pd.DataFrame(
        {
            "g": ["a"] * 100 + ["b"] * 100 + ["c"] * 5,
            "approved": [1] * 70 + [0] * 30 + [1] * 30 + [0] * 70 + [0] * 5,
        }
    )
    det = BiasDetector(df, ["g", "not_a_column"], outcome_column="approved")
    report = _quiet(det.full_audit)
    counts = report._ledger_counts()
    assert set(counts) >= {"finding", "clean", "not_testable", "below_minimum_size", "failed"}
    assert counts["finding"] >= 1
    rows = report.test_ledger
    assert any(r["subject"] == "not_a_column" and r["status"] == "not_testable" for r in rows)
    approved = [r for r in rows if r["outcome"] == "approved" and r["subject"] == "g"][0]
    assert approved["n_per_group"]["c"] == 5
    for key in (
        "subject",
        "outcome",
        "test",
        "n_per_group",
        "status",
        "reason",
        "family",
        "family_size",
    ):
        assert key in approved
    assert report.to_dict()["test_ledger_counts"] == counts


# ---------------------------------------------------------------------------
# G-03: one family, adjusted p-values kept, intervals, config read
# ---------------------------------------------------------------------------


def test_adjusted_p_values_are_kept_with_method_and_family_size():
    rng = np.random.default_rng(5)
    n = 300
    g = np.array(["a", "b"] * (n // 2))
    df = pd.DataFrame(
        {
            "g": g,
            "y1": (rng.random(n) < np.where(g == "a", 0.6, 0.3)).astype(int),
            "y2": (rng.random(n) < np.where(g == "a", 0.5, 0.4)).astype(int),
            "y3": (rng.random(n) < 0.5).astype(int),
        }
    )
    ledger: list = []
    _quiet(
        lambda: S.analyze_statistical_disparities(
            df,
            ["g"],
            ["y1", "y2", "y3"],
            [],
            include_quality_analysis=False,
            test_ledger=ledger,
        )
    )
    raw = np.array([r["pvalue"] for r in ledger])
    expected = benjamini_hochberg_correction(raw).adjusted_p_values
    got = np.array([r["adjusted_pvalue"] for r in ledger])
    assert np.allclose(got, expected, rtol=1e-12, atol=0)
    assert all(r["family_size"] == 3 for r in ledger)


def test_an_unknown_correction_method_raises():
    """Before: 'holm' ran no correction at all and reported raw p-values."""
    df = _rate_frame(100, 60, 100, 30)
    with pytest.raises(ConfigurationError):
        S.analyze_statistical_disparities(df, ["g"], ["y"], [], correction_method="holm")


def test_significance_follows_the_callers_alpha():
    """p of about 0.03 is not a finding at alpha 0.01. Before, with no
    correction the fixed 0.05 band graded it marginally significant."""
    df = _rate_frame(200, 110, 200, 88)
    res = _quiet(
        lambda: S.analyze_statistical_disparities(
            df,
            ["g"],
            ["y"],
            [],
            significance_level=0.01,
            correction_method=None,
            include_quality_analysis=False,
        )
    )
    assert res == []
    control = _quiet(
        lambda: S.analyze_statistical_disparities(
            df,
            ["g"],
            ["y"],
            [],
            significance_level=0.05,
            correction_method=None,
            include_quality_analysis=False,
        )
    )
    assert len(control) == 1 and 0.01 < control[0].pvalue < 0.05


def test_the_detector_config_is_read():
    """Before: config was stored and read nowhere."""
    df = _rate_frame(15, 15, 15, 0, col="approved")
    plain = _quiet(lambda: BiasDetector(df, ["g"], outcome_column="approved").analyze_disparities())
    assert plain == []
    small = _quiet(
        lambda: BiasDetector(
            df, ["g"], outcome_column="approved", config={"min_group_size": 10}
        ).analyze_disparities()
    )
    assert [d.feature for d in small] == ["approved"]
    with pytest.raises(ConfigurationError):
        BiasDetector(df, ["g"], config={"alpha": 1.5})
    with pytest.raises(ConfigurationError):
        BiasDetector(df, ["g"], config={"correction": "holm"})


def test_the_rate_difference_interval_is_newcombe_and_signed_against_the_reference():
    """0 of 40 against 12 of 40: the Wald interval took its width from one group."""
    df = _rate_frame(40, 0, 40, 12)
    r = _quiet(
        lambda: S.analyze_statistical_disparities(
            df, ["g"], ["y"], [], include_quality_analysis=False
        )
    )[0]
    assert r.reference_group == "b" and r.reference_basis == "most favourable group"
    nc = newcombe_difference_ci(0, 40, 12, 40)
    assert r.confidence_interval[0] == pytest.approx(nc.lower_bound, rel=1e-12)
    assert r.confidence_interval[1] == pytest.approx(nc.upper_bound, rel=1e-12)
    assert r.confidence_interval[1] < 0
    ratio = r.group_statistics["a"]
    assert ratio["ratio_vs_reference"] == pytest.approx(0.0, abs=1e-12)
    assert ratio["ratio_ci"] is not None


def test_effect_sizes_carry_a_bootstrap_interval():
    df = _rate_frame(150, 90, 150, 45)
    r = _quiet(
        lambda: S.analyze_statistical_disparities(
            df, ["g"], ["y"], [], include_quality_analysis=False
        )
    )[0]
    lo, hi = r.effect_size_ci
    assert lo <= r.effect_size <= hi
    assert "bootstrap" in r.effect_size_ci_method


def test_audit_scope_corrects_every_module_in_one_family():
    df = pd.DataFrame(
        {
            "gender": ["male"] * 150 + ["female"] * 150,
            "approved": [1] * 100 + [0] * 50 + [1] * 50 + [0] * 100,
        }
    )
    det = BiasDetector(
        df,
        ["gender"],
        outcome_column="approved",
        benchmarks={"gender": {"male": 0.5, "female": 0.5}},
    )
    report = _quiet(lambda: det.full_audit(correction_scope="audit"))
    tested = [r for r in report.test_ledger if r["pvalue"] is not None]
    assert {r["kind"] for r in tested} >= {"representation", "outcome"}
    assert all(
        r["family"] == "audit" and r["family_size"] == len(tested) for r in report.test_ledger
    )
    for d in report.disparity_findings:
        assert d.family == "audit" and d.family_size == len(tested)
    module = _quiet(lambda: det.full_audit())
    families = {r["family"] for r in module.test_ledger if r["pvalue"] is not None}
    assert {"analyze_statistical_disparities", "detect_representation_bias"} <= families
    assert families <= {
        "analyze_statistical_disparities",
        "detect_representation_bias",
        "identify_proxy_variables",
    }


# ---------------------------------------------------------------------------
# G-05: test choice
# ---------------------------------------------------------------------------


def test_two_continuous_groups_use_welch_with_mann_whitney_beside_it():
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 3.0, 60)
    b = rng.normal(0.8, 0.5, 200)
    df = pd.DataFrame({"g": ["a"] * 60 + ["b"] * 200, "x": np.r_[a, b]})
    out = S.run_disparity_tests(df, "x", "g")
    welch = stats.ttest_ind(a, b, equal_var=False)
    assert out["test_name"] == "Welch's t-test"
    assert out["pvalue"] == pytest.approx(welch.pvalue, rel=1e-9)
    student = stats.ttest_ind(a, b, equal_var=True)
    assert abs(out["pvalue"] - student.pvalue) > 1e-6
    mw = out["secondary_tests"][0]
    assert mw["test"] == "Mann-Whitney U"
    assert mw["pvalue"] == pytest.approx(stats.mannwhitneyu(a, b).pvalue, rel=1e-9)


def test_a_2x2_table_uses_the_uncorrected_two_proportion_z_test():
    df = _rate_frame(100, 60, 100, 45)
    out = S.run_disparity_tests(df, "y", "g")
    table = np.array([[60, 40], [45, 55]])
    expected = stats.chi2_contingency(table, correction=False)[1]
    yates = stats.chi2_contingency(table, correction=True)[1]
    assert out["test_name"] == "Two-proportion z-test"
    assert out["pvalue"] == pytest.approx(expected, rel=1e-6)
    assert abs(out["pvalue"] - yates) > 1e-4


def _mid_p(a, b, c, d):
    n, row1, col1 = a + b + c + d, a + b, a + c
    support = np.arange(max(0, row1 + col1 - n), min(row1, col1) + 1)
    pmf = hypergeom.pmf(support, n, col1, row1)
    p_obs = hypergeom.pmf(a, n, col1, row1)
    less = pmf[pmf < p_obs * (1 - 1e-7)].sum()
    equal = pmf[np.abs(pmf - p_obs) <= p_obs * 1e-7].sum()
    return less + 0.5 * equal


def test_a_sparse_2x2_table_uses_lancaster_mid_p():
    df = _rate_frame(30, 6, 30, 0)
    out = S.run_disparity_tests(df, "y", "g")
    assert out["test_name"].startswith("Fisher's exact test (Lancaster mid-p)")
    assert out["pvalue"] == pytest.approx(_mid_p(6, 24, 0, 30), rel=1e-9)
    assert out["pvalue"] < stats.fisher_exact([[6, 24], [0, 30]])[1]


def test_a_sparse_larger_table_gets_a_monte_carlo_p_value():
    df = pd.DataFrame(
        {
            "g": ["a"] * 12 + ["b"] * 12 + ["c"] * 12,
            "y": [1] * 6 + [0] * 6 + [0] * 12 + [0] * 12,
        }
    )
    out = S.run_disparity_tests(df, "y", "g")
    assert "Monte Carlo permutation p-value" in out["test_name"]
    # The exact permutation p-value of this table: only the 3 tables that put
    # all six ones in one group are as extreme, of C(36, 6) equally likely ones.
    from math import comb

    exact = 3 * comb(12, 6) / comb(36, 6)  # 0.00142
    # 1999 permutations: Monte Carlo standard error about 0.0008.
    assert abs(out["pvalue"] - exact) < 0.005
    assert out["pvalue"] > 0
    assert "low validity" not in out["test_name"]


def test_differences_are_taken_against_a_declared_reference_group():
    df = pd.DataFrame(
        {
            "g": ["a"] * 100 + ["b"] * 100 + ["c"] * 100,
            "y": [1] * 70 + [0] * 30 + [1] * 50 + [0] * 50 + [1] * 20 + [0] * 80,
        }
    )
    r = _quiet(
        lambda: S.analyze_statistical_disparities(
            df,
            ["g"],
            ["y"],
            [],
            include_quality_analysis=False,
            reference_groups={"g": "b"},
        )
    )[0]
    assert r.reference_group == "b" and r.reference_basis == "declared"
    assert r.group_statistics["a"]["difference_vs_reference"] == pytest.approx(0.2, abs=1e-12)
    assert r.group_statistics["c"]["difference_vs_reference"] == pytest.approx(-0.3, abs=1e-12)
    assert r.disparity_magnitude == pytest.approx(0.3, abs=1e-12)
    spread = r.spread
    assert spread["max_minus_min"] == pytest.approx(0.5, abs=1e-12)
    assert spread["between_group_sd_debiased"] < spread["between_group_sd_observed"]


def test_cramers_v_is_bias_corrected():
    """Rates 0.50 against 0.55 over 400 rows: the old V (on the Yates
    chi-square, uncorrected for small-sample bias) was 0.045, a measured
    association for a gap the bias correction shows is within noise."""
    df = _rate_frame(200, 100, 200, 110)
    out = S.compute_effect_sizes(df, "y", "g")
    assert out["effect_sizes"]["cramers_v"]["value"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# G-58: the docstrings say what the code does
# ---------------------------------------------------------------------------


def test_the_docstrings_describe_the_code():
    assert "missing rates" in S.__doc__
    assert "error rates" not in S.__doc__
    doc = BiasDetector.detect_historical_patterns.__doc__
    assert "cardinality" in doc
    assert "column names and values" not in doc
