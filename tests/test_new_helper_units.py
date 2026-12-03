"""First examination of nine shared readers and validators the P2 fix waves added.

Each is run on healthy input with the expected value written out by hand (never
copied from the output), on the degenerate inputs where its claim becomes
undefined, and with its defect put back (the sabotage recorded in
docs/surface-grading-2026-11-29-helpers.json). Four defects were found and fixed:

* ``read_as_numbers`` / ``read_binary`` / ``value_key`` / ``matches_value`` read a
  string with Python's digit grouping as a number, so the intersection code
  ``"1_2"`` was the class 12 and the label ``"0_1"`` a positive, and refused a
  ``Decimal`` 0/1 column (what a database NUMERIC arrives as) that astype(float)
  and pd.to_numeric both read.
* ``value_key`` / ``matches_value`` compared integers through float64, so the
  codes 2**53 and 2**53 + 1 were one class; ``value_label`` wrote 1e30 as 31
  digits no row held.
* ``read_binary_columns`` reported a missing y_pred as readable (zero rows hold
  no row that is not 0 or 1).
* ``is_employment_domain`` read "hire purchase", "car hire" and "self-employed
  lending" as employment selection (the US four-fifths pack), and did not read
  "rehiring", "lay off", "human resources" or "talent acquisition" as it.

``validate_parameter`` let an int beyond the float range escape as OverflowError
instead of the ConfigurationError it documents.
"""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics._metric_direction import metric_value_range
from vfairness.evaluation.vfairness_metrics._statistics import validate_parameter
from vfairness.evaluation.vfairness_metrics._validation import (
    matches_value,
    read_as_numbers,
    read_binary,
    value_key,
    value_label,
)
from vfairness.exceptions import ConfigurationError
from vfairness.operations.cicd._labels import read_binary_columns
from vfairness.preprocessing.bias_detection import adverse_impact as AI

BIG = 2**53 + 1  # the first integer a float64 cannot hold


def _same(actual, expected):
    """Element-wise equal, NaN equal to NaN, never by exact float identity of NaN."""
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape, (actual, expected)
    assert np.array_equal(np.isnan(actual), np.isnan(expected)), (actual, expected)
    ok = ~np.isnan(expected)
    assert actual[ok] == pytest.approx(expected[ok]), (actual, expected)


# --- metric_value_range ------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["demographic_parity_difference", "Demographic Parity Difference",
     "demographic-parity-difference", "  EQUALIZED_ODDS_DIFFERENCE ",
     "disparate_impact_ratio_with_ci", "worst_group_accuracy", "adverse_impact_ratio",
     "auroc_parity"],
)  # fmt: skip
def test_a_rate_or_ratio_metric_lives_in_the_unit_interval(name):
    assert metric_value_range(name) == (0.0, 1.0)


@pytest.mark.parametrize(
    "name",
    ["", "   ", None, 5, "nan", "brier_score", "net_benefit_parity", "ndkl", "theil_index",
     "calibration_difference", "mean_absolute_error_difference", "not_a_metric"],
)  # fmt: skip
def test_an_undeclared_range_is_none_never_a_made_up_interval(name):
    assert metric_value_range(name) is None


# --- validate_parameter --------------------------------------------------------


@pytest.mark.parametrize(
    "value, kwargs, expected",
    [(0.05, {}, 0.05), (np.float64(0.5), {}, 0.5), (np.float32(0.25), {}, 0.25),
     (0, {"low_inclusive": True}, 0.0), (1, {"high_inclusive": True}, 1.0),
     (np.int64(7), {"high": None}, 7.0), (1e9, {"high": None}, 1e9),
     (-2.5, {"low": -3.0, "high": -2.0}, -2.5)],
)  # fmt: skip
def test_validate_parameter_returns_a_number_inside_its_range_as_float(value, kwargs, expected):
    out = validate_parameter(value, "p", **kwargs)
    assert isinstance(out, float)
    assert out == pytest.approx(expected)


@pytest.mark.parametrize(
    "value, kwargs",
    [(True, {"high_inclusive": True}), (np.bool_(True), {"high": None}), (False, {"low_inclusive": True}),
     ("0.05", {}), (" 0.05 ", {}), (None, {}), (Decimal("0.05"), {}), ([0.05], {}),
     (float("nan"), {}), (float("inf"), {"high": None}), (float("-inf"), {"low": -1e300}),
     (0, {}), (1, {}), (0.0, {}), (1.0, {}), (-1e-12, {"low_inclusive": True}),
     (1 + 1e-12, {"high_inclusive": True}), (0, {"high": None}),
     (10**400, {"high": None}), (-(10**400), {"low": -1e300, "high": None})],
)  # fmt: skip
def test_validate_parameter_refuses_what_is_not_a_finite_number_in_range(value, kwargs):
    with pytest.raises(ConfigurationError) as info:
        validate_parameter(value, "alpha", fn="some_function", **kwargs)
    assert "some_function: alpha must be" in str(info.value)


def test_validate_parameter_range_ends_follow_the_inclusive_flags():
    # Healthy control beside the refusals: the same ends are accepted when the
    # caller declares them part of the range.
    assert validate_parameter(0, "x", low_inclusive=True, high_inclusive=True) == 0.0
    assert validate_parameter(1, "x", low_inclusive=True, high_inclusive=True) == 1.0
    assert validate_parameter(0.5, "x", low_inclusive=True, high_inclusive=True) == 0.5


# --- read_as_numbers -------------------------------------------------------------


def test_read_as_numbers_reads_every_spelling_of_a_number():
    values = [True, np.bool_(False), 1, np.int64(0), 1.0, "1", " 0 ", "+1", "-0", "1.0", "2.5",
              Decimal("1"), Fraction(1, 2)]  # fmt: skip
    _same(read_as_numbers(values), [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 2.5, 1, 0.5])


def test_read_as_numbers_leaves_nan_where_a_row_spells_no_number():
    values = ["yes", None, np.nan, pd.NA, pd.NaT, "", " ", "0x1", b"1", 1 + 0j, "1_2", "0_1"]
    _same(read_as_numbers(values), [np.nan] * len(values))


def test_read_as_numbers_keeps_numeric_and_nullable_columns():
    _same(read_as_numbers(pd.Series([1, 0, None], dtype="Int64")), [1, 0, np.nan])
    _same(read_as_numbers(pd.Series([True, None], dtype="boolean")), [1, np.nan])
    _same(read_as_numbers(pd.Series(["1", None], dtype="string")), [1, np.nan])
    _same(read_as_numbers(pd.Series(["1", "0"], dtype="category")), [1, 0])
    _same(read_as_numbers(np.array([[1, 0], [0, 1]])), [1, 0, 0, 1])
    _same(read_as_numbers([np.inf, -np.inf]), [np.inf, -np.inf])
    assert read_as_numbers([]).size == 0


# --- read_binary ---------------------------------------------------------------


def test_read_binary_accepts_a_0_1_column_in_every_spelling():
    values = [0, 1, True, False, np.bool_(True), "1", " 0 ", "+1", "1.0", -0.0, Decimal("0"), 1.0]
    nums, problem = read_binary(values, "y")
    assert problem is None
    _same(nums, [0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1])


def test_read_binary_leaves_absent_rows_to_the_caller():
    nums, problem = read_binary([None, np.nan, pd.NA, pd.NaT, 0, 1], "y")
    assert problem is None
    _same(nums, [np.nan, np.nan, np.nan, np.nan, 0, 1])


@pytest.mark.parametrize(
    "values, n_bad, hint",
    [([0, 1, 2, 1], 1, "code it 0/1"),
     ([0.2, 0.7, 1.0, 0.0], 2, "thresholded into 0/1 decisions"),
     (["yes", "no", "yes"], 3, "code it 0/1"),
     ([np.inf, 0, 1], 1, "code it 0/1"),
     ([10**30, 0], 1, "code it 0/1"),
     (["0_1", "1", "0"], 1, "code it 0/1"),
     (["1_0", "0_0", 1], 2, "code it 0/1"),
     ([-0.5, 0, 1], 1, "code it 0/1"),
     (["nan", 1], 1, "code it 0/1")],
)  # fmt: skip
def test_read_binary_names_every_row_that_is_not_a_0_or_1(values, n_bad, hint):
    _, problem = read_binary(values, "y")
    assert problem is not None
    assert f"y holds {n_bad} of {len(values)} row(s) that are not a 0 or 1" in problem
    assert hint in problem


# --- matches_value / value_key / value_label ----------------------------------------


@pytest.mark.parametrize(
    "values, declared, expected",
    [([0, 1, 2], 1, [False, True, False]),
     ([0.0, 1.0, 2.0, np.nan], 1, [False, True, False, False]),
     (["0", "1", " 1", "1.0", "+1"], 1, [False, True, True, True, True]),
     ([0, 1], "1", [False, True]),
     ([True, False, "True"], True, [True, False, True]),
     (["a", "b", "A", "a "], "a", [True, False, False, False]),
     ([None, np.nan, "None"], "None", [False, False, True]),
     ([None, 1, np.nan], None, [False, False, False]),
     ([np.nan, 1], np.nan, [False, False]),
     ([1, pd.NA], pd.NA, [False, False]),
     (["1_2", "12", 12], 12, [False, True, True]),
     (["1_2", "12"], "1_2", [True, False]),
     ([2**53, BIG, str(BIG), np.int64(BIG), float(2**53)], BIG, [False, True, True, True, False]),
     ([2**53, BIG, float(2**53)], 2**53, [True, False, True]),
     ([10**30, 10**30 + 1], 10**30, [True, False]),
     (pd.Series([1, None], dtype="Int64"), 1, [True, False]),
     ([], 1, [])],
)  # fmt: skip
def test_matches_value_matches_by_text_or_by_exact_number(values, declared, expected):
    assert matches_value(values, declared).tolist() == expected


def test_value_key_makes_every_spelling_of_one_number_one_class():
    keys = {
        value_key(v) for v in [1, 1.0, True, np.bool_(True), "1", " 1 ", "1.0", "+1", Decimal(1)]
    }
    assert keys == {1.0}
    assert value_key(0.5) == value_key("0.50") == pytest.approx(0.5)


@pytest.mark.parametrize("absent", [None, np.nan, pd.NA, pd.NaT, float("nan")])
def test_value_key_of_an_absent_value_is_none(absent):
    assert value_key(absent) is None


def test_value_key_keeps_distinct_values_distinct():
    assert value_key("a") == "a"
    assert value_key("1_2") == "1_2"
    assert value_key("1_2") != value_key("12")
    assert value_key(BIG) != value_key(2**53)
    assert value_key(str(BIG)) == value_key(BIG) == value_key(np.int64(BIG)) == BIG
    assert value_key(10**30) != value_key(10**30 + 1)
    # A non-finite number is keyed by its text, never by NaN (which equals nothing).
    assert value_key(np.inf) == value_key("inf") == "inf"


@pytest.mark.parametrize(
    "key, label",
    [(1.0, "1"), (0.0, "0"), (-0.0, "0"), (2.0, "2"), (0.5, "0.5"), (np.float64(3.0), "3"),
     (None, "None"), ("a", "a"), (BIG, str(BIG)), (10**30, "1" + "0" * 30),
     (1e30, "1e+30"), (float("inf"), "inf")],
)  # fmt: skip
def test_value_label_writes_only_digits_the_value_holds(key, label):
    assert value_label(key) == label


# --- read_binary_columns -------------------------------------------------------------


def test_read_binary_columns_reads_0_1_columns_in_every_spelling():
    y_true = [0, 1, True, "1", " 0", "+1"]
    y_pred = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    t, p, lp, pp = read_binary_columns(y_true, y_pred)
    assert lp is None and pp is None
    _same(t, [0, 1, 1, 1, 0, 1])
    _same(p, [1, 1, 0, 0, 1, 0])


@pytest.mark.parametrize(
    "y_true, y_pred, label_n, pred_n",
    [([0, 1, 1, 0], [0.2, 0.8, 0.6, 0.1], None, 4),
     ([0, 1, 2, 1], [0, 1, 1, 0], 1, None),
     ([0, np.nan, 1, None], [0, 1, 1, 0], 2, None),
     (pd.Series([1, None, 0], dtype="Int64"), [0, 1, 1], 1, None),
     (["yes", "no"], ["1", "0_1"], 2, 1),
     ([np.inf, 0], [0, 1], 1, None)],
)  # fmt: skip
def test_read_binary_columns_refuses_a_column_with_any_row_not_0_or_1(
    y_true, y_pred, label_n, pred_n
):
    _, _, lp, pp = read_binary_columns(y_true, y_pred)
    n = len(np.asarray(y_pred))
    if label_n is None:
        assert lp is None
    else:
        assert f"y_true holds {label_n} of {n} row(s) that are not a 0 or 1" in lp
        assert "neither the positive nor the negative arm" in lp
    if pred_n is None:
        assert pp is None
    else:
        assert f"y_pred holds {pred_n} of {n} row(s) that are not a 0 or 1" in pp
        assert "thresholded into decisions first" in pp


def test_read_binary_columns_names_a_missing_column():
    _, p, lp, pp = read_binary_columns([0, 1, 1], None)
    assert lp is None
    assert p.size == 0
    assert pp is not None and pp.startswith("no y_pred was supplied")
    _, _, lp, pp = read_binary_columns(None, [0, 1, 1])
    assert lp is not None and lp.startswith("no y_true was supplied")
    assert pp is None


# --- is_employment_domain ------------------------------------------------------------


@pytest.mark.parametrize(
    "domain",
    ["hiring", "Hiring", "HIRING!", "employment", "job-screening", "Job_screening", "staffing agency",
     "Recruitment", "new hires", "applicant screening for jobs", "workforce", "personnel",
     "layoff", "lay-off", "Lay-Offs", "lay off decisions", "lay_offs", "rehiring", "Rehire",
     "human resources", "Talent-Acquisition", "self-employed hiring", "plant hiring",
     "hiring (2025)"],
)  # fmt: skip
def test_an_employment_domain_is_read_as_employment(domain):
    assert AI.is_employment_domain(domain) is True


@pytest.mark.parametrize(
    "domain",
    ["shirt", "third-party lending", "promotion", "Promotions", "termination",
     "credit determination", "unemployment benefits", "jobless benefits", "hire purchase credit",
     "Hire-Purchase", "car hire", "equipment hire", "self-employed lending",
     "self employment income", "jobscreening", "human resourcesful", "", "   ", None, 0],
)  # fmt: skip
def test_a_word_fragment_or_another_sense_is_not_employment(domain):
    assert AI.is_employment_domain(domain) is False


@pytest.mark.parametrize("domain", ["hire purchase", "car hire", "self-employed lending"])
def test_credit_and_rental_domains_do_not_get_the_us_employment_pack(domain):
    assert AI.resolve_rule_pack("US", domain)["pack"] != "us_employment"
    # Control: an employment domain in the same jurisdiction still gets it.
    assert AI.resolve_rule_pack("US", "rehiring")["pack"] == "us_employment"


def test_no_nan_reaches_the_identity_of_a_class():
    # A set of keys with a NaN in it would hold one class per NaN row.
    keys = {value_key(v) for v in [np.nan, float("nan"), None, pd.NA, 1, "1"]}
    assert keys == {None, 1.0}
    assert not any(isinstance(k, float) and math.isnan(k) for k in keys)


# --- Through the callers ----------------------------------------------------------------


def test_intersection_codes_stay_distinct_classes_in_multiclass_selection_rates():
    # Group a is assigned "1_2" or "2_1", group b "12" or "2_1", 100 rows each.
    # Read through float(), "1_2" was the class 12, so class "12" read 100/200 in
    # both groups: a difference of 0.0 published beside two real gaps of 0.5.
    from vfairness.evaluation.vfairness_metrics.output_metrics import (
        multiclass_selection_rates,
    )

    pred = ["1_2"] * 100 + ["2_1"] * 100 + ["12"] * 100 + ["2_1"] * 100
    group = ["a"] * 200 + ["b"] * 200
    out = multiclass_selection_rates(pred, group, reference="b")
    assert out["status"] == "measured"
    assert sorted(out["classes"]) == ["12", "1_2", "2_1"]
    assert out["rates"]["a"]["1_2"] == pytest.approx(100 / 200)
    assert out["rates"]["a"]["12"] == pytest.approx(0 / 200)
    assert out["rates"]["b"]["12"] == pytest.approx(100 / 200)
    assert out["rates"]["a"]["2_1"] == pytest.approx(out["rates"]["b"]["2_1"])
    gap = {c["class"]: c["difference"] for c in out["comparisons"] if c["group"] == "a"}
    assert gap["12"] == pytest.approx(0 / 200 - 100 / 200)


def test_the_gate_measures_a_label_list_mixing_booleans_and_text():
    # np.asarray turned [True, "0", ...] into text, so True was no number and the
    # gate refused a 0/1 label column as "not a 0 or 1 (for example True)".
    from vfairness.operations.cicd.gate import GateConfig, ModelFairnessGate

    eod = "equalized_odds_difference"
    n = 400
    y_true = [True, "0"] * n  # alternating positive and negative, both groups
    y_pred = [1, 0] * (n // 2) + [0, 0] * (n // 2)  # a predicts every positive, b none
    group = np.array(["a"] * n + ["b"] * n)
    decision = ModelFairnessGate(config=GateConfig(metrics=[eod], thresholds={eod: 0.1})).evaluate(
        y_true, y_pred, group
    )
    ev = next(e for e in decision.metric_evaluations if e.metric_name == eod)
    # Equalized odds is max(|TPR gap|, |FPR gap|): TPR a = 200/200, b = 0/200;
    # FPR is 0 in both.
    assert ev.value == pytest.approx(max(abs(200 / 200 - 0 / 200), abs(0 / 200 - 0 / 200)))
    assert ev.verdict == "beyond"
