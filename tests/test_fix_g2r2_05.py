"""G2-R2 fix wave, batch G2R2-05: third fixes, each closed at its source.

The second re-audit found each second fix closed the inputs it named and left
the class open one input over. Each class is now closed where it starts, pinned
here with a healthy control and sabotaged (record:
``docs/surface-grading-2026-12-01-fix-g2r2-05.json``):

* is_employment_domain / resolve_rule_pack: a positive rule (a decision about a
  person's job with the deciding organisation), measured on a labelled set of
  279 domains, replaces the phrase lists.
* check_geographic_redlining_risk: a continuous outcome is read on its central
  95% range for the unit means too, and a gap is a finding only where the
  between-unit variation is measurably above zero.
* linear_proxy_use and the other proxy functions read their columns through one
  reader that leaves out an infinite cell by name and count; overflowing terms
  are refused.
* identify_proxy_variables / multivariate_proxy_leakage read numbers held as
  text as numbers, with a warning.
* calculate_representation_ratio echoes only a finite number; get_explanation
  reads a numpy False as a split region; ThresholdResult.summary says an
  unmeasured threshold in words.
"""

from __future__ import annotations

import decimal
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_FIXTURE = Path(__file__).parent / "fixtures" / "employment_domain_labelled_set.json"


def _strict(obj):
    return json.dumps(obj, allow_nan=False, default=str)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ===========================================================================
# is_employment_domain and resolve_rule_pack: a positive rule on a labelled set.
# ===========================================================================


def _labelled():
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


def _confusion(rows):
    from vfairness.preprocessing.bias_detection.adverse_impact import is_employment_domain

    tp = fp = fn = tn = 0
    wrong = []
    for domain, label, *_ in rows:
        got = is_employment_domain(domain)
        tp += got and label
        fp += got and not label
        fn += label and not got
        tn += not got and not label
        if got != label:
            wrong.append(domain)
    return tp, fp, fn, tn, wrong


def test_the_labelled_set_has_both_directions_and_enough_rows():
    data = _labelled()
    rows = data["development"] + data["held_out"]
    assert len(rows) >= 80
    labels = [r[1] for r in rows]
    assert sum(labels) >= 40 and len(labels) - sum(labels) >= 40


def test_the_development_set_is_read_as_labelled():
    """Before the positive rule: precision 0.687, recall 0.864 (26 false
    employment readings, 9 missed). The one miss left is named."""
    tp, fp, fn, tn, wrong = _confusion(_labelled()["development"])
    assert fp == 0
    assert set(wrong) <= {"candidate sourcing for engineering roles"}
    assert tp / (tp + fn) >= 0.98


def test_the_held_out_set_keeps_precision_and_recall():
    """Labelled after the rule was written and measured once: before 0.735 /
    0.862, after 0.933 / 0.966. The three misses are named."""
    tp, fp, fn, tn, wrong = _confusion(_labelled()["held_out"])
    assert tp / (tp + fp) >= 0.9 and tp / (tp + fn) >= 0.9
    assert set(wrong) <= {
        "video interview scoring",
        "employee wellbeing survey",
        "hiring a bouncy castle",
    }


_AUDIT_NEIGHBOURS = [
    "verification of employment for mortgage applicants",
    "employment and income verification for mortgage applicants",
    "mortgage underwriting: verification of employment",
    "employer verification for personal loans",
    "employer details on loan applications",
    "employment practices liability insurance pricing",
    "skip hire pricing",
    "minibus hire",
    "dress hire",
    "marquee hire",
    "minibus hiring",
    "hiring out vehicles",
    "volunteer recruitment",
    "survey respondent recruitment",
    "user research recruitment",
    "customer recruitment",
    "model training job monitoring",
]


@pytest.mark.parametrize("domain", _AUDIT_NEIGHBOURS)
def test_credit_insurance_rental_and_unpaid_decisions_are_not_employment(domain):
    from vfairness.preprocessing.bias_detection.adverse_impact import (
        is_employment_domain,
        resolve_rule_pack,
    )

    assert is_employment_domain(domain) is False
    assert resolve_rule_pack("US", domain)["pack"] == "unspecified"
    assert resolve_rule_pack("NYC", domain)["pack"] == "unspecified"


@pytest.mark.parametrize(
    "domain",
    [
        "employment check",
        "pre-employment check",
        "pre-employment screening for job applicants",
        "hiring decisions",
        "job applicants",
        "loan officer hiring",
        "hiring at an insurance company",
        "staff hiring at a car hire firm",
        "new hire onboarding risk",
    ],
)
def test_control_decisions_about_a_job_are_employment(domain):
    from vfairness.preprocessing.bias_detection.adverse_impact import (
        is_employment_domain,
        resolve_rule_pack,
    )

    assert is_employment_domain(domain) is True
    assert resolve_rule_pack("US", domain)["pack"] == "us_employment"


def test_the_screen_does_not_cite_the_employment_guidelines_for_a_mortgage():
    from vfairness.preprocessing.bias_detection.adverse_impact import adverse_impact_screen

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": rng.choice(["a", "b"], 400), "y": rng.integers(0, 2, 400)})
    out = _quiet(
        adverse_impact_screen,
        df,
        ["g"],
        "y",
        jurisdiction="US",
        domain="verification of employment for mortgage applicants",
    )
    # Before: pack us_employment, citing '29 CFR 1607.4(D) (Uniform Guidelines
    # on Employee Selection Procedures)'.
    assert out["pack"]["name"] == "unspecified"
    assert "Uniform Guidelines" not in _strict(out)
    hiring = _quiet(adverse_impact_screen, df, ["g"], "y", jurisdiction="US", domain="hiring")
    assert hiring["pack"]["name"] == "us_employment"
    assert "Uniform Guidelines" in _strict(hiring)


def test_the_use_case_set_agrees_with_its_labels():
    """The map_domain_to_use_case labelled set (G2-R fix B7): a domain is
    employment exactly when its use case is 'recruitment'. Where this
    version's map_domain_to_use_case gets the label right, the two agree."""
    from vfairness.legal import map_domain_to_use_case
    from vfairness.preprocessing.bias_detection.adverse_impact import is_employment_domain

    rows = [r for r in _labelled()["development"] if r[2].startswith("use case ")]
    assert len(rows) == 81
    for domain, label, source in rows:
        use_case = source[len("use case ") :]
        assert is_employment_domain(domain) is (use_case == "recruitment"), domain
    # So wherever map_domain_to_use_case reads a domain of this set as its
    # label says, it agrees with the rule that picks the rule pack.
    agree = [
        (map_domain_to_use_case(d) == "recruitment") is is_employment_domain(d)
        for d, _label, source in rows
        if map_domain_to_use_case(d) == source[len("use case ") :]
    ]
    assert all(agree)


# ===========================================================================
# check_geographic_redlining_risk: a finding needs measurable between-unit variation.
# ===========================================================================


def _redline(df, **kw):
    from vfairness.preprocessing.bias_detection.historical import check_geographic_redlining_risk

    return _quiet(check_geographic_redlining_risk, df, "zip", "y", **kw)


def _gap_found(r):
    return any("outcome disparity" in f for f in r["findings"])


def _zips(drop, n=100, seed=1, outlier=None, units=6):
    rng = np.random.default_rng(seed)
    z = np.repeat([f"z{i}" for i in range(units)], n)
    y = rng.normal(50000, 10000, units * n)
    y[z == "z0"] -= drop
    if outlier is not None:
        y[(units * n) // 2 + 50] = outlier
    return pd.DataFrame({"zip": z, "y": y})


@pytest.mark.parametrize("outlier", [1e6, 2e6])
def test_one_extreme_row_on_noise_is_not_a_redlining_pattern(outlier):
    """Before: 16 and 20 findings in 20 seeds of pure noise, score 0.4, some
    beside a debiased between-unit SD of 0.0."""
    hits = sum(_gap_found(_redline(_zips(0, seed=s, outlier=outlier))) for s in range(20))
    assert hits == 0
    r = _redline(_zips(0, seed=0, outlier=outlier))
    assert r["outcome_analysis"]["gap_scale"]["n_rows_winsorised"] >= 1
    _strict(r)


def test_one_extreme_row_among_small_units_is_not_a_pattern():
    """20 zips of 30 rows, one income of 2,000,000: before 20 of 20."""
    hits = 0
    for s in range(20):
        df = _zips(0, n=30, seed=s, units=20)
        df.loc[s, "y"] = 2e6
        hits += _gap_found(_redline(df))
    assert hits == 0


@pytest.mark.parametrize("kind", ["pareto_1.5", "lognormal_1.5"])
def test_heavy_tailed_noise_is_not_a_redlining_pattern(kind):
    """Before: Pareto(1.5) incomes over 20 zips of 50 rows, 15 of 20; lognormal
    sigma 1.5 over 50 zips of 30 rows, 12 of 20."""
    hits = 0
    for s in range(20):
        rng = np.random.default_rng(s)
        if kind == "pareto_1.5":
            z, y = np.repeat([f"z{i}" for i in range(20)], 50), (rng.pareto(1.5, 1000) + 1) * 3e4
        else:
            z, y = (
                np.repeat([f"z{i}" for i in range(50)], 30),
                np.exp(rng.normal(np.log(5e4), 1.5, 1500)),
            )
        hits += _gap_found(_redline(pd.DataFrame({"zip": z, "y": y})))
    assert hits == 0


@pytest.mark.parametrize("outlier", [None, 2e5, 2e6])
def test_a_real_zip_gap_is_still_found_beside_its_variation(outlier):
    """Power on the fix wave's gap case: 20 of 20 seeds, each finding with a
    debiased between-unit SD above zero and an F test below alpha."""
    for s in range(20):
        r = _redline(_zips(25000, seed=s, outlier=outlier))
        assert _gap_found(r), s
        oa = r["outcome_analysis"]
        assert oa["unit_with_max_gap"] == "z0"
        assert oa["between_unit_sd_debiased"] > 0 and oa["between_unit_f_test_p"] < 0.05
        assert oa["gap_not_a_finding"] is None


def test_a_thirty_percent_drop_at_thirty_rows_keeps_its_power():
    """Before 18 of 20, after 17 of 20; the misses are gaps under the 15% line."""
    found = sum(_gap_found(_redline(_zips(15000, n=30, seed=s))) for s in range(20))
    assert found >= 16, found


def test_a_gap_without_variation_says_why_it_is_not_a_finding():
    rng = np.random.default_rng(5)
    z = np.repeat([f"z{i}" for i in range(30)], 4)
    df = pd.DataFrame({"zip": z, "y": (rng.random(120) < 0.9).astype(int)})
    r = _redline(df, min_unit_size=1, shrinkage_strength=0)
    oa = r["outcome_analysis"]
    assert not _gap_found(r) and r["redlining_risk_score"] == pytest.approx(0.0)
    assert oa["between_unit_f_test_p"] > 0.05
    assert "do not measurably differ" in oa["gap_not_a_finding"]
    _strict(r)


def test_control_a_two_valued_planted_gap_is_found():
    rng = np.random.default_rng(0)
    z = np.repeat([f"z{i}" for i in range(6)], 100)
    y = (rng.random(600) < np.where(z == "z0", 0.15, 0.5)).astype(int)
    r = _redline(pd.DataFrame({"zip": z, "y": y}))
    assert _gap_found(r) and r["outcome_analysis"]["between_unit_f_test_p"] < 0.05


# ===========================================================================
# linear_proxy_use and the proxy functions: one reader for non-finite data.
# ===========================================================================


def _lp_frame(n=400, seed=1):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 2, n).astype(float)
    return pd.DataFrame({"z": z, "x1": z + rng.normal(0, 0.5, n), "x2": rng.normal(0, 1, n)})


@pytest.mark.parametrize("column, value", [("x1", np.inf), ("x1", -np.inf), ("z", np.inf)])
def test_an_infinite_cell_is_left_out_by_name_and_count(column, value):
    """Before: status 'measured', model_association NaN, n_rows 400 and
    n_rows_dropped 0, a NaN bound threshold, and strict JSON raised."""
    from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use

    df = _lp_frame()
    df.loc[:4, column] = value
    r, msgs = _caught(linear_proxy_use, df, "z", {"x1": 1.0, "x2": 0.5}, n_bootstrap=100)
    assert r["status"] == "measured" and r["n_rows"] == 395
    assert r["n_rows_dropped_non_finite"] == 5
    assert r["non_finite_cells_by_column"] == {column: 5}
    assert any("5 row(s) hold an infinite value" in m for m in msgs)
    # The reading is the one taken without those rows, recomputed independently.
    clean = _quiet(
        linear_proxy_use,
        df.iloc[5:].reset_index(drop=True),
        "z",
        {"x1": 1.0, "x2": 0.5},
        n_bootstrap=100,
    )
    assert r["model_association"] == pytest.approx(clean["model_association"])
    assert r["state"] == clean["state"]
    _strict(r)


@pytest.mark.parametrize("big, coef", [(1e300, 1.0), (None, 1e200)])
def test_terms_that_overflow_are_refused_not_read(big, coef):
    from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use

    df = _lp_frame()
    if big is not None:
        df.loc[:4, "x1"] = big
    r = _quiet(linear_proxy_use, df, "z", {"x1": coef, "x2": 0.5}, n_bootstrap=100)
    assert r["status"] == "could_not_check" and r["state"] == "could_not_check"
    assert "overflows" in r["reason"] and "['x1']" in r["reason"]
    assert r.get("model_association") is None
    _strict(r)


def test_control_healthy_linear_proxy_is_measured():
    from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use

    r = _quiet(linear_proxy_use, _lp_frame(), "z", {"x1": 1.0, "x2": 0.5}, n_bootstrap=100)
    assert r["status"] == "measured" and r["n_rows"] == 400
    assert r["n_rows_dropped_non_finite"] == 0 and r["state"] == "used_by_model"
    df = _lp_frame()
    y = df["x1"] + 0.5 * df["x2"]
    expected = np.corrcoef(y, df["z"])[0, 1] ** 2
    assert r["model_association"] == pytest.approx(expected, rel=1e-9)


def test_the_other_proxy_readers_count_an_infinite_cell():
    from sklearn.linear_model import LogisticRegression

    from vfairness.preprocessing.bias_detection.proxy import (
        compute_proxy_correlations,
        multivariate_proxy_leakage,
    )
    from vfairness.preprocessing.bias_detection.proxy_use import assess_proxy_use

    base = _lp_frame()
    df = base.copy()
    df.loc[:4, "x1"] = np.inf
    cpc = _quiet(compute_proxy_correlations, df, "x1", "z", n_permutations=0)
    assert cpc["sample_size"] == 395 and cpc["n_rows_infinite_left_out"] == 5
    model = LogisticRegression().fit(base[["x1", "x2"]], base["z"])
    out, msgs = _caught(
        assess_proxy_use,
        df,
        "z",
        {"x1": 0.5},
        predict=lambda X: model.predict_proba(X[["x1", "x2"]].to_numpy(dtype=float))[:, 1],
        model_features=["x1", "x2"],
        n_permutations=5,
        n_bootstrap=20,
    )
    # Before: a model that cannot read an infinity made the whole decomposition
    # a could-not-check; one that can was decomposed with it in the rows.
    assert out["status"] == "measured" and out["n_rows_non_finite_input"] == 5
    assert out["decomposition"]["n_rows_supplied"] == 395
    assert any("infinite model input" in m for m in msgs)
    _r, msgs = _caught(
        multivariate_proxy_leakage,
        df,
        ["z"],
        feature_columns=["x1", "x2"],
        n_permutations=20,
        n_bootstrap=0,
    )
    assert any("5 row(s) hold an infinite predictor value" in m for m in msgs)


# ===========================================================================
# identify_proxy_variables / multivariate_proxy_leakage: numbers held as text.
# ===========================================================================


def _income_frame(as_text, effect=0.9, n=500):
    rng = np.random.default_rng(0)
    race = rng.choice(["a", "b"], n)
    income = pd.Series(effect * (race == "b") + rng.normal(0, 0.6, n))
    if as_text:
        income = income.map(lambda v: f"{v:.2f}")
    return pd.DataFrame({"race": race, "income": income, "x": rng.normal(0, 1, n)})


@pytest.mark.parametrize("as_text", [False, True])
def test_a_proxy_held_as_two_decimal_text_is_found(as_text):
    """Before: as floats a finding at 0.558; as 2-decimal text 'clean' at a
    cross-validated 0.277, with no warning and nothing unassessed."""
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables

    r, msgs = _caught(
        identify_proxy_variables, _income_frame(as_text), ["race"], feature_columns=["income"]
    )
    row = r.test_ledger[0]
    assert row["status"] == "finding"
    floats = _quiet(
        identify_proxy_variables, _income_frame(False), ["race"], feature_columns=["income"]
    )
    assert row["association"] == pytest.approx(floats.test_ledger[0]["association"], abs=0.01)
    if as_text:
        assert row["feature_read_as"] == "numbers held as text, read as numbers"
        assert any("hold numbers and were read as numbers" in m for m in msgs)
    else:
        assert "feature_read_as" not in row


@pytest.mark.parametrize("as_text", [False, True])
def test_the_leakage_model_reads_numbers_held_as_text(as_text):
    """Before: floats AUC 0.791 'high'; 2-decimal text AUC 0.566 'low' with
    columns_not_used empty and no warning."""
    from vfairness.preprocessing.bias_detection.proxy import multivariate_proxy_leakage

    r, msgs = _caught(
        multivariate_proxy_leakage,
        _income_frame(as_text),
        ["race"],
        feature_columns=["income", "x"],
        n_permutations=99,
        n_bootstrap=0,
    )
    floats = _quiet(
        multivariate_proxy_leakage,
        _income_frame(False),
        ["race"],
        feature_columns=["income", "x"],
        n_permutations=99,
        n_bootstrap=0,
    )
    assert r[0].auc == pytest.approx(floats[0].auc, abs=0.02)
    assert r[0].auc > 0.7 and r[0].auc_pvalue < 0.05
    methods = {c["column"]: c["method"] for c in r[0].encoded_columns}
    if as_text:
        assert methods == {"income": "numbers_held_as_text"}
        assert any("enter the leakage model as numbers" in m for m in msgs)
    else:
        assert methods == {}


def test_control_codes_written_with_digits_stay_text():
    from vfairness.preprocessing.bias_detection._encoding import _numbers_held_as_text

    rng = np.random.default_rng(3)
    zips = pd.Series(rng.integers(10000, 10060, 300)).astype(str)
    assert _numbers_held_as_text("zip", zips) is None
    lead = pd.Series(rng.integers(0, 600, 300)).map(lambda v: f"0{v:04d}")
    assert _numbers_held_as_text("code", lead) is None
    ids = pd.Series([f"r{i}x" for i in range(300)])
    assert _numbers_held_as_text("ref", ids) is None
    # An absence marker is missing and counted (G2-R3: 'n/a' and 'unknown' used
    # to count against the 95% and sent 10% of them back to the categories).
    mixed = pd.Series([f"{v:.2f}" for v in rng.normal(size=90)] + ["n/a"] * 10)
    read = _numbers_held_as_text("income", mixed)
    assert read.n_absent == 10 and int(read.numbers.isna().sum()) == 10
    # Words that are no absence marker: past 5% the column is refused, not read
    # as categories; below, read with them missing.
    words = pd.Series([f"{v:.2f}" for v in rng.normal(size=90)] + ["see note"] * 10)
    assert _numbers_held_as_text("income", words).numbers is None
    mostly = pd.Series([f"{v:.2f}" for v in rng.normal(size=98)] + ["see note"] * 2)
    read = _numbers_held_as_text("income", mostly)
    assert read.n_unreadable == 2 and int(read.numbers.isna().sum()) == 2


def test_control_nominal_columns_keep_text_as_categories():
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables

    r, msgs = _caught(
        identify_proxy_variables,
        _income_frame(True),
        ["race"],
        feature_columns=["income"],
        nominal_columns=["income"],
    )
    assert "feature_read_as" not in r.test_ledger[0]
    assert not any("read as numbers" in m for m in msgs)


def test_control_an_identifier_is_still_unassessed():
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables

    df = _income_frame(False)
    df["ref"] = [f"r{i}x" for i in range(len(df))]
    r, msgs = _caught(identify_proxy_variables, df, ["race"], feature_columns=["ref"])
    assert [row["status"] for row in r.test_ledger] == ["not_testable"]
    assert "occurs more than once" in r.test_ledger[0]["reason"]


# ===========================================================================
# Smaller issues.
# ===========================================================================


@pytest.mark.parametrize(
    "benchmark, echoed",
    [
        (pd.NA, None),
        (decimal.Decimal("NaN"), None),
        (np.float32(0.5), 0.5),
        (np.nan, None),
        (0.5, 0.5),
    ],
)
def test_the_benchmark_is_echoed_only_as_a_finite_number(benchmark, echoed):
    """Before: pd.NA and Decimal('NaN') were echoed and json.dumps raised
    TypeError; np.float32(0.5) was measured and echoed as a float32."""
    from vfairness.preprocessing.bias_detection.representation import (
        calculate_representation_ratio,
    )

    df = pd.DataFrame({"sex": ["f"] * 40 + ["m"] * 60})
    r = _quiet(calculate_representation_ratio, df, "sex", "f", benchmark)
    assert r["benchmark_proportion"] == echoed
    assert echoed is None or type(r["benchmark_proportion"]) is float
    json.dumps(r, allow_nan=False)
    if echoed is None:
        assert r["measurement_status"] == "could_not_measure"
    else:
        assert r["representation_ratio"] == pytest.approx(0.4 / echoed)


def _threshold_report(contiguous):
    from vfairness.post_processing.threshold_optimization.analyzer import (
        FeasibleRegion,
        ThresholdAnalysisReport,
    )

    region = FeasibleRegion(
        0.01, 0.99, assessed=True, n_searched=100, n_feasible=27, contiguous=contiguous,
        n_distinct_scores=200, n_distinct_decisions=90, score_resolution_sufficient=True,
        n_trivial_feasible=2,
    )  # fmt: skip
    return ThresholdAnalysisReport(
        feasible_regions={"demographic_parity": region},
        optimal_thresholds={"demographic_parity": 0.5},
        threshold_results=[],
        recommendations=[],
    )


@pytest.mark.parametrize("flag", [False, np.False_, 0, np.bool_(False)])
def test_a_false_contiguous_flag_of_any_type_reads_as_split(flag):
    """Before: np.False_ is not ``False``, so the region read as one range."""
    from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalyzer

    analyzer = ThresholdAnalyzer.__new__(ThresholdAnalyzer)
    report = _threshold_report(flag)
    out = analyzer.get_explanation(report)
    assert "NOT ONE RANGE for demographic_parity" in out.summary
    # The report's JSON form carries a plain bool (a numpy flag broke json.dumps).
    region = report.to_dict()["feasible_regions"]["demographic_parity"]
    assert region["contiguous"] is False
    json.dumps(report.to_dict(), allow_nan=False)


@pytest.mark.parametrize("flag", [True, np.True_, 1, None])
def test_control_a_true_or_unknown_flag_is_not_called_split(flag):
    from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalyzer

    analyzer = ThresholdAnalyzer.__new__(ThresholdAnalyzer)
    out = analyzer.get_explanation(_threshold_report(flag))
    assert "NOT ONE RANGE" not in out.summary


@pytest.mark.parametrize("bad", [float("nan"), np.float32("nan"), None, float("inf")])
def test_an_unmeasured_threshold_prints_in_words(bad):
    """Before: a NaN group threshold printed '  A: nan'; None raised TypeError."""
    from vfairness.post_processing.threshold_optimization.optimizer import ThresholdResult

    text = ThresholdResult(None, {"A": bad, "B": 0.4213}, [], {}, None).summary()
    assert "  A: NOT MEASURED (no threshold was chosen)" in text
    assert "  B: 0.4213" in text and ": nan" not in text
    if bad is not None:  # None is the group-specific form, not a missing global one
        text = ThresholdResult(bad, {}, [], {}, None).summary()
        assert "Global Threshold: NOT MEASURED (no threshold was chosen)" in text
    assert "Global Threshold: 0.5000" in ThresholdResult(0.5, {}, [], {}, None).summary()
