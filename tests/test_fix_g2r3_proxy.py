"""G2-R3 fix wave, proxy readers and the redlining gate.

The third re-audit wrote new cases for each rule and found each one tuned to the
cases it was built on. Where a reader cannot be sure it now says so; a confident
"clean" on data that was not read as intended is the outcome these pins guard
against (record: ``docs/surface-grading-2026-12-01-fix-g2r3-proxy.json``):

* numbers held as text: one explicit parser (units, separators decided per
  column, absence markers counted) for the proxy screen and the leakage model;
  a column of numbers that cannot be read safely is not testable, never a
  category; a 5-digit amount is no longer taken for a postcode by its width.
  Measured on a labelled set of 73 columns (the examiner's 33 and 40 new ones,
  frozen before the fix): ``fixtures/numbers_as_text_cases.py``.
* non-finite and extreme values: an infinite attribute value is no group; a
  spread that overflows or underflows floating point is a could-not-check in
  the shared estimator and in linear_proxy_use; a nullable Float64 column is a
  number.
* check_geographic_redlining_risk: each unit is also tested against the rest,
  Holm-adjusted over the units, so a single extreme unit is not diluted by the
  omnibus F test.
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_CASES_PATH = Path(__file__).parent / "fixtures" / "numbers_as_text_cases.py"


def _cases():
    spec = importlib.util.spec_from_file_location("numbers_as_text_cases", _CASES_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CASES


def _strict(obj):
    return json.dumps(obj, allow_nan=False)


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
# Numbers held as text: the labelled set, read by the shared reader.
# ===========================================================================

#: Numbers the reader refuses, by design: two decimal conventions in one
#: column, and 8% of a word that is not an absence marker. Refused, not read as
#: categories.
_REFUSED_BY_DESIGN = {"N22 mixed conventions", "N23 2dp with 8pct unlisted word"}

#: Codes the reader takes for numbers. None in this set: dense 3-digit codes
#: with no name, no leading zero and no gap ("C06") are read as codes by their
#: flat spread. A code column used with a bell-shaped popularity and no other
#: mark is the known limit (measured on a held-out set); name it in
#: nominal_columns.
_CODES_READ_AS_NUMBERS: set = set()


def _read_all():
    from vfairness.preprocessing.bias_detection._encoding import _numbers_held_as_text

    out = {}
    for i, (name, source, truth, build) in enumerate(_cases()):
        race, values, col, _nominal = build(np.random.default_rng(1000 + i))
        series = pd.Series(values)
        if pd.api.types.is_numeric_dtype(series):
            continue
        read = _numbers_held_as_text(col, series)
        if read is None:
            out[name] = (truth, "categories", None)
        elif read.numbers is None:
            out[name] = (truth, "refused", read)
        else:
            out[name] = (truth, "numbers", read)
    return out


def test_the_labelled_set_has_both_directions_and_new_cases():
    cases = _cases()
    assert len(cases) == 73
    assert sum(1 for c in cases if c[1] == "examiner") == 33
    assert sum(1 for c in cases if c[1] == "new") == 40
    assert sum(1 for c in cases if c[2] == "codes") == 13


def test_no_column_of_numbers_is_read_as_categories():
    """Before (base a73609f9, through the public screen): 15 of 60 numeric
    columns read as categories, 4 of them 'clean' with no warning ('$20.53',
    '20,53', 2-decimal text with 8% 'unknown', '52.3k'); 23 refused although
    readable ('$53,211.47', '53 211.47', 'CHF' suffix, decimal comma wide,
    Indian grouping, accounting negatives)."""
    read = _read_all()
    numbers = {n: r for n, r in read.items() if r[0] == "numbers"}
    as_categories = sorted(n for n, r in numbers.items() if r[1] == "categories")
    refused = {n for n, r in numbers.items() if r[1] == "refused"}
    assert as_categories == []
    assert refused == _REFUSED_BY_DESIGN
    assert len(numbers) == 60 and len(numbers) - len(refused) == 58


def test_codes_stay_codes():
    read = _read_all()
    codes = {n: r for n, r in read.items() if r[0] == "codes"}
    as_numbers = {n for n, r in codes.items() if r[1] == "numbers"}
    assert as_numbers == _CODES_READ_AS_NUMBERS
    assert not any(r[1] == "refused" for r in codes.values())


def test_absence_markers_are_missing_and_counted():
    read = _read_all()
    _t, how, r = read["I7 wage 2dp 8pct unknown"]
    assert how == "numbers" and r.n_absent == 42 and r.n_unreadable == 0
    assert int(r.numbers.isna().sum()) == 42
    _t, how, r = read["N12 2dp with N/A and blanks"]
    assert how == "numbers" and r.n_absent == 34


@pytest.mark.parametrize(
    "text, value",
    [
        ("$53,211.47", 53211.47),
        ("53.211,47 \u20ac", 53211.47),
        ("CHF 53'211.50", 53211.5),
        ("53\u2019211.50", 53211.5),
        ("(1,234.00)", -1234.0),
        ("\u22125.25", -5.25),
        ("52.3k", 52300.0),
        ("1.2 Mio EUR", 1.2e6),
        ("5,21,234.50", 521234.5),
        ("+20.53", 20.53),
    ],
)
def test_one_written_amount_reads_to_its_value(text, value):
    from vfairness.preprocessing.bias_detection._encoding import _numbers_held_as_text

    r = _numbers_held_as_text("amount", pd.Series([text] * 60))
    assert r is not None and r.numbers is not None, (text, r and r.reason)
    assert float(r.numbers.iloc[0]) == pytest.approx(value)


def _wages(fmt, effect=0.6, n=500, seed=33):
    rng = np.random.default_rng(seed)
    race = rng.choice(["a", "b"], n)
    w = 20 + effect * (race == "b") + rng.normal(0, 0.6, n)
    return pd.DataFrame({"race": race, "wage": [fmt(i, v) for i, v in enumerate(w)]}), w


@pytest.mark.parametrize(
    "label, fmt",
    [
        ("dollar", lambda i, v: f"${v:.2f}"),
        ("decimal comma", lambda i, v: f"{v:.2f}".replace(".", ",")),
        ("8pct unknown", lambda i, v: f"{v:.2f}" if i % 12 else "unknown"),
        ("German with euro", lambda i, v: f"{v:.2f}".replace(".", ",") + " \u20ac"),
    ],
)
def test_the_screen_finds_a_proxy_held_in_a_written_format(label, fmt):
    """Before: 'clean' at Somers' D 0.128 (0.111 with 'unknown') for a 0.425
    proxy, no warning, nothing unassessed."""
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables

    df, w = _wages(fmt)
    r, msgs = _caught(identify_proxy_variables, df, ["race"], feature_columns=["wage"])
    row = r.test_ledger[0]
    assert row["status"] == "finding", row
    assert row["feature_read_as"] == "numbers held as text, read as numbers"
    floats = df.assign(wage=np.where(df["wage"].isin(["unknown"]), np.nan, w))
    expected = _quiet(identify_proxy_variables, floats, ["race"], feature_columns=["wage"])
    assert row["association"] == pytest.approx(expected.test_ledger[0]["association"], abs=0.01)
    assert row["text_read"]["absence_markers_read_as_missing"] == (42 if "unknown" in label else 0)
    assert any("were read as numbers" in m for m in msgs)
    _strict(row)


def _salaries(n=600, seed=21, effect=0.9):
    rng = np.random.default_rng(seed)
    race = rng.choice(["a", "b"], n)
    v = effect * (race == "b") + rng.normal(0, 0.6, n)
    return race, np.round(52000 + 9000 * v)


def test_a_five_digit_salary_is_not_a_postcode():
    """Before: integer salaries held as 5-digit text matched the postcode reader
    by width, were rolled up by prefix, and a 'high' leakage (AUC 0.82 from the
    floats) read 'low' (0.64)."""
    from vfairness.preprocessing.bias_detection.proxy import multivariate_proxy_leakage

    race, sal = _salaries()
    text = pd.DataFrame({"race": race, "income": [f"{v:.0f}" for v in sal]})
    floats = pd.DataFrame({"race": race, "income": sal})
    kw = dict(feature_columns=["income"], n_permutations=99, n_bootstrap=0)
    r = _quiet(multivariate_proxy_leakage, text, ["race"], **kw)[0]
    f = _quiet(multivariate_proxy_leakage, floats, ["race"], **kw)[0]
    assert [c["method"] for c in r.encoded_columns] == ["numbers_held_as_text"]
    assert r.auc == pytest.approx(f.auc, abs=0.01) and r.severity == f.severity


def test_control_digit_codes_in_blocks_stay_codes():
    """Codes handed out in blocks (3-digit, gaps between them) and a ZIP column
    stay categories and are rolled up by prefix."""
    from vfairness.preprocessing.bias_detection._encoding import _numbers_held_as_text
    from vfairness.preprocessing.bias_detection.proxy import identify_proxy_variables

    rng = np.random.default_rng(5)
    race = rng.choice(["a", "b"], 1000)
    blocks_b = list(range(100, 200)) + list(range(800, 900))
    code = [str(rng.choice(blocks_b) if r == "b" else rng.choice(range(400, 600))) for r in race]
    assert _numbers_held_as_text("income", pd.Series(code)) is None
    df = pd.DataFrame({"race": race, "dept": code})
    row = _quiet(identify_proxy_variables, df, ["race"], feature_columns=["dept"]).test_ledger[0]
    assert row["status"] == "finding" and "feature_read_as" not in row
    zips = pd.Series(rng.integers(90000, 96000, 500)).astype(str)
    assert _numbers_held_as_text("zip", zips) is None
    # A few stray words do not turn a ZIP column into amounts.
    assert _numbers_held_as_text("zip", pd.concat([zips, pd.Series(["see file"] * 10)])) is None
    assert _numbers_held_as_text("area", zips.map(lambda z: "0" + z[1:])) is None


def test_numbers_that_cannot_be_read_safely_are_not_testable():
    """8% of a word the reader does not know: before, target-encoded and read
    as a category; now not testable in the screen and left out of the leakage
    model, each with the reason."""
    from vfairness.preprocessing.bias_detection.proxy import (
        identify_proxy_variables,
        multivariate_proxy_leakage,
    )

    df, _w = _wages(lambda i, v: "see note" if i % 12 == 0 else f"{v:.2f}")
    df["x"] = np.random.default_rng(1).normal(size=len(df))
    r, msgs = _caught(identify_proxy_variables, df, ["race"], feature_columns=["wage"])
    row = r.test_ledger[0]
    assert row["status"] == "not_testable"
    assert "could not be read safely" in row["reason"] and "92%" in row["reason"]
    assert any("UNASSESSED, not clean" in m and "wage" in m for m in msgs)
    leak, msgs = _caught(
        multivariate_proxy_leakage,
        df,
        ["race"],
        feature_columns=["wage", "x"],
        n_permutations=19,
        n_bootstrap=0,
    )
    assert [c["column"] for c in leak[0].columns_not_used] == ["wage"]
    assert "could not be read safely" in leak[0].columns_not_used[0]["reason"]
    assert any("left out of the leakage model" in m for m in msgs)


def test_a_decimal_mark_that_cannot_be_told_is_refused():
    from vfairness.preprocessing.bias_detection._encoding import _numbers_held_as_text

    values = pd.Series(["1.234", "1,234", "999", "2.500", "3,750", "640"] * 20)
    r = _numbers_held_as_text("amount", values)
    assert r is not None and r.numbers is None
    assert "decimal mark cannot be told" in r.reason
    # One reading only: "999" beside "1,234" is grouped thousands.
    r = _numbers_held_as_text("amount", pd.Series(["1,234", "999", "12,500", "640"] * 20))
    assert r.numbers is not None and float(r.numbers.iloc[0]) == pytest.approx(1234.0)
    assert float(r.numbers.iloc[2]) == pytest.approx(12500.0)


def test_control_words_and_dates_are_not_numbers():
    from vfairness.preprocessing.bias_detection._encoding import _numbers_held_as_text

    assert _numbers_held_as_text("d", pd.Series(["2024-01-05", "2023-11-30"] * 50)) is None
    assert _numbers_held_as_text("s", pd.Series([f"street {i}a" for i in range(100)])) is None
    assert _numbers_held_as_text("r", pd.Series([f"A{i}" for i in range(100)])) is None


# ===========================================================================
# Non-finite and extreme values.
# ===========================================================================


def _lp_frame(n=400, seed=7, scale=1.0):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 2, n).astype(float)
    return pd.DataFrame(
        {
            "z": z,
            "x1": (z + rng.normal(0, 0.5, n)) * scale,
            "x2": (z + rng.normal(0, 0.5, n)) * scale,
        }
    )


def _apu(df, model):
    from vfairness.preprocessing.bias_detection.proxy_use import assess_proxy_use

    return _caught(
        assess_proxy_use,
        df,
        "z",
        {"x1": 0.5},
        predict=lambda X: model.predict_proba(np.asarray(X, dtype=float))[:, 1],
        model_features=["x1", "x2"],
        n_permutations=5,
        n_bootstrap=20,
    )


def test_an_infinite_attribute_value_is_no_group():
    """Before: z = inf on the 40 rows with the largest x1 became the advantaged
    group 'inf', n_rows_no_readable_attribute 0."""
    from sklearn.linear_model import LogisticRegression

    ref = _lp_frame()
    model = LogisticRegression().fit(ref[["x1", "x2"]], ref["z"])
    df = ref.copy()
    df.loc[df["x1"].nlargest(40).index, "z"] = np.inf
    out, msgs = _apu(df, model)
    dec = out["decomposition"]
    assert out["n_rows_no_readable_attribute"] == 40
    assert out["n_rows_non_finite_attribute"] == 40
    assert {dec["group_advantaged"], dec["group_disadvantaged"]} == {"0.0", "1.0"}
    assert dec["n_rows_supplied"] == 360
    assert any("infinite value of 'z'" in m for m in msgs)
    _strict(out)
    healthy, _m = _apu(ref, model)
    assert healthy["n_rows_non_finite_attribute"] == 0
    assert healthy["decomposition"]["n_rows_supplied"] == 400


def test_the_leakage_model_reads_no_infinite_class():
    from vfairness.preprocessing.bias_detection.proxy import multivariate_proxy_leakage

    df = _lp_frame()
    df["z"] = np.where(df["z"] > 0, 1.0, 0.0)
    df.loc[:29, "z"] = np.inf
    out, msgs = _caught(
        multivariate_proxy_leakage,
        df,
        ["z"],
        feature_columns=["x1", "x2"],
        n_permutations=19,
        n_bootstrap=0,
    )
    r = out[0]
    assert r.n_rows_non_finite_attribute == 30 and r.n_samples == 370 and r.n_classes == 2
    assert any("infinite value of 'z'" in m for m in msgs)
    _strict(r.to_dict())


def test_an_object_column_holding_an_infinity_is_read_by_the_same_rule():
    from vfairness.preprocessing.bias_detection.proxy import compute_proxy_correlations

    df = _lp_frame()
    df["g"] = pd.Series(np.where(df["z"] > 0, "b", "a"), dtype=object)
    df.loc[:4, "g"] = float("inf")
    r = _quiet(compute_proxy_correlations, df, "x1", "g", n_permutations=0)
    assert r["sample_size"] == 395 and r["n_rows_infinite_left_out"] == 5


@pytest.mark.parametrize("scale", [1e-155, 1e-160])
def test_terms_that_underflow_are_refused_not_read(scale):
    """Before: status measured, state not_used, 'No part of the model's score
    reaches the thresholds' for a 0.71 association."""
    from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use

    r = _quiet(linear_proxy_use, _lp_frame(scale=scale), "z", {"x1": 1.0, "x2": 1.0})
    assert r["status"] == "could_not_check" and r["state"] == "could_not_check"
    assert "varies by less than floating point" in r["reason"]
    assert r.get("model_association") is None
    _strict(r)


def test_an_attribute_whose_variance_underflows_is_refused():
    from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use

    df = _lp_frame()
    rng = np.random.default_rng(1)
    df["age"] = (40 + 10 * df["z"] + rng.normal(0, 5, len(df))) * 1e-160
    r = _quiet(linear_proxy_use, df, "age", {"x1": 1.0, "x2": 1.0})
    assert r["status"] == "could_not_check" and "underflows" in r["reason"]


@pytest.mark.parametrize("scale", [1.0, 1e-140, 1e100, 1e140])
def test_control_representable_scales_are_measured(scale):
    from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use
    from vfairness.preprocessing.bias_detection.proxy import compute_proxy_correlations

    df = _lp_frame(scale=scale)
    r = _quiet(linear_proxy_use, df, "z", {"x1": 1.0, "x2": 1.0})
    expected = np.corrcoef((df["x1"] + df["x2"]) / scale, df["z"])[0, 1] ** 2
    assert r["status"] == "measured" and r["state"] == "used_by_model"
    assert r["model_association"] == pytest.approx(expected, rel=1e-9)
    c = _quiet(compute_proxy_correlations, df, "x1", "z", n_permutations=0)
    assert c["primary_correlation"] == pytest.approx(
        abs(np.corrcoef(df["x1"] / scale, df["z"])[0, 1]), rel=1e-9
    )


@pytest.mark.parametrize("scale", [1e160, 1e-170])
def test_a_feature_whose_spread_leaves_the_float_range_is_not_measured(scale):
    """Before: at 1e160 |Pearson r| 0.0 and at 1e-170 1.0, both 'measured', for
    a 0.73 association."""
    from vfairness.evaluation.vfairness_metrics.discovery import association_strength
    from vfairness.preprocessing.bias_detection.proxy import compute_proxy_correlations

    df = _lp_frame()
    df["x1"] = df["x1"] * scale
    r, msgs = _caught(compute_proxy_correlations, df, "x1", "z", n_permutations=19)
    assert r["measurement_status"] == "could_not_measure" and r["risk_level"] is None
    assert np.isnan(r["primary_correlation"]) and r["pvalue"] is None
    assert any("floating point" in m for m in msgs)
    assert np.isnan(_quiet(association_strength, df["x1"], df["z"], b_nominal=True))


@pytest.mark.parametrize("dtype", ["Float64", "Int64-attribute", "both"])
def test_a_nullable_numeric_column_is_a_number(dtype):
    """Before: a healthy Float64 feature (no NA) was read as nominal, the
    estimator correlation_ratio, NaN, could_not_measure, and json.dumps raised;
    the screen said not_testable for the same 0.73 proxy."""
    from vfairness.preprocessing.bias_detection.proxy import (
        compute_proxy_correlations,
        identify_proxy_variables,
    )

    base = _lp_frame()[["z", "x1"]]
    df = base.copy()
    if dtype in ("Float64", "both"):
        df["x1"] = df["x1"].astype("Float64")
    if dtype in ("Int64-attribute", "both"):
        df["z"] = df["z"].astype("Int64")
    expected = abs(np.corrcoef(base["x1"], base["z"])[0, 1])
    c = _quiet(compute_proxy_correlations, df, "x1", "z", n_permutations=19)
    assert c["estimator"] == "abs_pearson" and c["measurement_status"] == "measured"
    assert c["primary_correlation"] == pytest.approx(expected, rel=1e-12)
    _strict(c)
    row = _quiet(identify_proxy_variables, df, ["z"], feature_columns=["x1"]).test_ledger[0]
    assert row["status"] == "finding" and row["association"] == pytest.approx(expected)


def test_control_a_nullable_boolean_stays_nominal():
    from vfairness import _association as assoc

    assert not assoc.is_numeric_side(pd.Series([True, False], dtype="boolean"))
    assert not assoc.is_numeric_side(pd.Series([True, False]))
    assert assoc.is_numeric_side(pd.Series([1.5, 2.0], dtype="Float64"))


# ===========================================================================
# check_geographic_redlining_risk: one extreme unit against the rest.
# ===========================================================================


def _redline(df, **kw):
    from vfairness.preprocessing.bias_detection.historical import check_geographic_redlining_risk

    return _quiet(check_geographic_redlining_risk, df, "zip", "y", **kw)


def _found(r):
    return any("Potential redlining pattern" in f for f in r["findings"])


def _units(rng, n_units, rows, draw, shift=None):
    zs, ys = [], []
    for u in range(n_units):
        y = draw(rng, rows)
        if shift is not None:
            y = shift(u, y)
        zs += [f"z{u:03d}"] * rows
        ys.append(y)
    return pd.DataFrame({"zip": zs, "y": np.concatenate(ys)})


def _binary(p):
    return lambda r, n: (r.random(n) < p).astype(float)


def _one_low_zip(seed, rows=40, low=0.1):
    rng = np.random.default_rng(500 + seed)
    return _units(
        rng, 100, rows, _binary(0.5), lambda u, y: _binary(low)(rng, len(y)) if u == 0 else y
    )


def test_one_extreme_zip_among_many_is_found():
    """Before: 100 zips of 40 rows, one approved at 10% against 50%: found in 14
    of 40 seeds, 26 withheld by the F gate. After: 40 of 40 (20 pinned here)."""
    found = 0
    for s in range(20):
        r = _redline(_one_low_zip(s))
        found += _found(r)
        if _found(r):
            assert r["outcome_analysis"]["unit_with_max_gap"] == "z000"
    assert found >= 19, found


def test_the_examiner_repro_names_the_unit_the_test_shows():
    rng = np.random.default_rng(502)
    zs = [f"z{u:03d}" for u in range(100) for _ in range(40)]
    y = (rng.random(4000) < 0.5).astype(float)
    y[:40] = np.random.default_rng(0).random(40) < 0.1
    r = _redline(pd.DataFrame({"zip": zs, "y": y}))
    oa = r["outcome_analysis"]
    assert _found(r) and oa["between_unit_f_test_p"] > 0.05
    assert oa["units_differing_from_rest"] == ["z000"]
    assert oa["unit_vs_rest_min_adjusted_p"] < 0.05 and oa["unit_vs_rest_n_units_tested"] == 100
    assert oa["gap_not_a_finding"] is None
    _strict(r)


@pytest.mark.parametrize(
    "design",
    [
        "binary .5, 100x20",
        "binary .05, 100x20",
        "ratings 1-5, 50x20",
        "normal, 10 zips sd 4x, 100x20",
        "t(2), 100x20",
        "binary .35, 100x5, units of 5",
    ],
)
def test_the_unit_test_adds_no_false_finding_on_null_data(design):
    """20 seeds of each null design: a finding the F test did not show (one only
    the unit test made) must not occur. Measured over 40 seeds on 14 null
    designs: the same false-finding counts before and after (those of the F
    test at its level, 4/40 and 2/40 on binary .5)."""
    normal = lambda r, n: r.normal(50000, 10000, n)  # noqa: E731
    draws = {
        "binary .5, 100x20": (100, 20, _binary(0.5), None),
        "binary .05, 100x20": (100, 20, _binary(0.05), None),
        "ratings 1-5, 50x20": (
            50,
            20,
            lambda r, n: r.choice([1, 2, 3, 4, 5], n, p=[0.05, 0.05, 0.1, 0.6, 0.2]).astype(float),
            None,
        ),
        "normal, 10 zips sd 4x, 100x20": (
            100,
            20,
            normal,
            lambda u, y: (y - 50000) * 4 + 50000 if u < 10 else y,
        ),
        "t(2), 100x20": (100, 20, lambda r, n: 50000 + 10000 * r.standard_t(2, n), None),
        # Units of five rows: one with no positive has a variance of 0, which
        # without the floor would make its gap infinitely significant.
        "binary .35, 100x5, units of 5": (100, 5, _binary(0.35), None),
    }
    k, rows, draw, shift = draws[design]
    kw = {"min_unit_size": 5, "shrinkage_strength": 5} if rows == 5 else {}
    by_unit_test_only = 0
    for s in range(20):
        r = _redline(_units(np.random.default_rng(500 + s), k, rows, draw, shift), **kw)
        oa = r["outcome_analysis"]
        if _found(r) and not (oa["between_unit_f_test_p"] < 0.05):
            by_unit_test_only += 1
    assert by_unit_test_only == 0


def test_a_withheld_gap_says_both_tests():
    rng = np.random.default_rng(5)
    z = np.repeat([f"z{i}" for i in range(30)], 4)
    df = pd.DataFrame({"zip": z, "y": (rng.random(120) < 0.9).astype(int)})
    r = _redline(df, min_unit_size=1, shrinkage_strength=0)
    oa = r["outcome_analysis"]
    assert not _found(r)
    assert "no unit differs from the other rows" in oa["gap_not_a_finding"]
    assert oa["units_differing_from_rest"] == []
    _strict(r)
