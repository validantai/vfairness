"""G2-R3 fix wave, shared readers: the defect classes the third examiner found open.

Each is pinned with a healthy control and sabotaged (record:
``docs/surface-grading-2026-12-01-fix-g2r3-shared.json``):

* Reference shares (vfairness._reference_shares): shares summing to 1.001 from
  rounding were refused as "cannot be proportions"; labels matching no reference
  key ('female' against 'F', float32 codes against float keys) published every
  reference group at ratio 0.0, gap -0.5; ndkl's warning said "read as
  proportions" beside its refusal; Decimal shares and np.int64 keys broke strict
  JSON.
* selection_diagnostics: a declared reference with no labelled row, or below the
  floor, was compared ("measured" with NaN), and a declared 1 missed float 1.0.
* The adversarial probes: the 50-point minimum guarded a clean reading only, so a
  clean model on its decision boundary was flagged at n=1 on every seed.
* _json_boundary._null_for_json: a labelled Series lost its labels, an indexed
  DataFrame its index, two NaN keys merged; Decimal, Interval, Timedelta and
  tuple keys raised TypeError.
* Thresholds: inverted endpoints read feasible, a partial search read as a
  measured infeasibility, and the contiguous flag was read four ways.
"""

from __future__ import annotations

import datetime
import decimal
import json
import warnings

import numpy as np
import pandas as pd
import pytest


def _strict(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# 1. Reference shares
# ---------------------------------------------------------------------------


def _ctb(df, bench):
    from vfairness.preprocessing.bias_detection.representation import compare_to_benchmark

    out, _ = _quiet(compare_to_benchmark, df, "g", bench)
    return out


def _drb(df, bench, **kw):
    from vfairness.preprocessing.bias_detection.representation import (
        detect_representation_bias,
    )

    out, _ = _quiet(
        detect_representation_bias,
        df,
        ["g"],
        benchmarks={"g": bench},
        include_intersectional=False,
        **kw,
    )
    return out[0]


@pytest.mark.parametrize("excess", [0.001, 0.004])
@pytest.mark.parametrize("n_a,n_b,n_rare", [(150, 141, 9), (120, 170, 10)])
def test_shares_summing_to_one_within_rounding_are_proportions(excess, n_a, n_b, n_rare):
    """Before: {a: .5005, b: .5005} with a rare unlisted group refused everywhere."""
    from vfairness.vision import bias_amplification, skew

    share = 0.5 + excess / 2
    bench = {"a": share, "b": share}
    df = pd.DataFrame({"g": ["a"] * n_a + ["b"] * n_b + ["rare"] * n_rare})
    n = n_a + n_b + n_rare
    expected = {"a": (n_a / n) / share, "b": (n_b / n) / share}

    ctb = _ctb(df, bench)
    for g, ratio in expected.items():
        assert ctb["representation_ratios"][g] == pytest.approx(ratio)
    _strict(ctb)
    drb = _drb(df, bench, min_benchmark_coverage=0.9).to_dict()
    for g, ratio in expected.items():
        assert drb["representation_ratios"][g] == pytest.approx(ratio)
    labels = list(df["g"])
    sk, _ = _quiet(skew, labels, bench)
    assert sk["available"] is True
    assert sk["perGroup"]["a"] == pytest.approx(np.log((n_a / n) / share), abs=1e-4)
    ba, _ = _quiet(bias_amplification, labels, bench)
    assert ba["available"] is True
    assert ba["perGroup"]["b"] == pytest.approx(n_b / n - share, abs=1e-4)


def test_control_shares_above_one_beyond_rounding_are_still_refused():
    from vfairness.vision import skew

    df = pd.DataFrame({"g": ["a"] * 150 + ["b"] * 141 + ["rare"] * 9})
    bench = {"a": 0.51, "b": 0.51}  # sums to 1.02, with an unlisted group
    ctb = _ctb(df, bench)
    assert ctb["representation_ratios"] == {}
    sk, _ = _quiet(skew, list(df["g"]), bench)
    assert sk["available"] is False


@pytest.mark.parametrize(
    "labels,bench",
    [
        (["female"] * 150 + ["male"] * 150, {"F": 0.5, "M": 0.5}),
        (["female"] * 100 + ["male"] * 200, {"w": 0.5, "m": 0.5}),
        (["x1"] * 120 + ["x2"] * 180, {"a": 0.4, "b": 0.6}),
    ],
)
def test_a_reference_no_label_matches_is_not_measured(labels, bench):
    """Before: both reference groups published at ratio 0.0, gap -0.5."""
    from vfairness.vision import bias_amplification, skew

    df = pd.DataFrame({"g": labels})
    ctb = _ctb(df, bench)
    assert ctb["representation_ratios"] == {} and ctb["gaps"] == {}
    assert ctb["measurement_status"] == "could_not_measure"
    assert labels[0] in ctb["benchmark_not_read_reason"]
    _strict(ctb)
    drb = _drb(df, bench).to_dict()
    assert drb["representation_ratios"] == {}
    assert drb["severity"] == "insufficient_data"
    assert labels[0] in drb["not_graded_reason"]
    _strict(drb)
    ba, _ = _quiet(bias_amplification, labels, {k.title(): v for k, v in bench.items()})
    assert ba["available"] is False and ba["maxAmplification"] is None
    assert all(v is None for v in ba["perGroup"].values())
    sk, _ = _quiet(skew, labels, bench)
    assert sk["available"] is False


def test_vision_case_kept_reference_no_label_matches_is_not_measured():
    """Before: 'female' / 'male' against {'Female', 'Male'} gave -0.5 each."""
    from vfairness.vision import bias_amplification

    ba, _ = _quiet(
        bias_amplification, ["female"] * 50 + ["male"] * 50, {"Female": 0.5, "Male": 0.5}
    )
    assert ba["available"] is False
    assert "female" in ba["reason"]


@pytest.mark.parametrize("n_x,absence_measured", [(30, False), (9, True)])
def test_an_absent_reference_group_is_measured_only_when_no_unmatched_label_can_hide_it(
    n_x, absence_measured
):
    """With 10% of the rows on an unnamed label, 'c' may be that label: not 0.0.

    With 3% (under the 5% the coverage rule allows), the absence stands.
    """
    df = pd.DataFrame({"g": ["a"] * 150 + ["b"] * (150 - n_x) + ["x"] * n_x})
    bench = {"a": 0.4, "b": 0.4, "c": 0.2}
    ctb = _ctb(df, bench)
    # At the default coverage rule (95%); a caller lowering it accepts more
    # unmatched rows, and the absence is then read at that rule.
    drb = _drb(df, bench).to_dict()
    if absence_measured:
        assert ctb["representation_ratios"]["c"] == pytest.approx(0.0)
        assert ctb["gaps"]["c"] == pytest.approx(-0.2)
        assert drb["representation_ratios"]["c"] == pytest.approx(0.0)
        assert drb["benchmark_groups_not_measured"] == []
    else:
        assert "c" not in ctb["representation_ratios"] and "c" not in ctb["gaps"]
        assert "c" in ctb["groups_not_measured"]
        assert ctb["benchmark_groups_absence_not_measured"] == ["c"]
        assert "c" not in drb["representation_ratios"]
        assert [e["group"] for e in drb["benchmark_groups_not_measured"]] == ["c"]
        assert "x" in drb["benchmark_groups_not_measured"][0]["reason"]
    # The matched groups are measured either way, at the stated shares.
    assert ctb["representation_ratios"]["a"] == pytest.approx((150 / 300) / 0.4)
    _strict(ctb)
    _strict(drb)


def test_the_weighted_re_read_keeps_an_unconfirmed_absence_unmeasured():
    df = pd.DataFrame({"g": ["a"] * 150 + ["b"] * 120 + ["x"] * 30})
    df["w"] = np.where(df["g"] == "a", 2.0, 1.0)
    drb = _drb(df, {"a": 0.4, "b": 0.4, "c": 0.2}, weight_column="w").to_dict()
    assert "c" not in drb["representation_ratios"]
    weighted_a = (150 * 2.0) / (150 * 2.0 + 120 + 30)
    assert drb["representation_ratios"]["a"] == pytest.approx(weighted_a / 0.4)
    _strict(drb)


@pytest.mark.parametrize("n_x,absence_measured", [(10, False), (2, True)])
def test_vision_reads_an_unconfirmed_absence_as_not_measured(n_x, absence_measured):
    from vfairness.vision import bias_amplification, skew

    labels = ["a"] * 50 + ["b"] * (50 - n_x) + ["x"] * n_x
    ref = {"a": 0.4, "b": 0.4, "c": 0.2}
    ba, _ = _quiet(bias_amplification, labels, ref)
    sk, _ = _quiet(skew, labels, ref)
    assert ba["perGroup"]["a"] == pytest.approx(0.5 - 0.4, abs=1e-4)
    if absence_measured:
        assert ba["perGroup"]["c"] == pytest.approx(-0.2)
        assert sk["absentGroups"] == ["c"] and sk["absenceNotMeasured"] == []
    else:
        assert ba["perGroup"]["c"] is None and ba["absenceNotMeasured"] == ["c"]
        assert sk["absentGroups"] == [] and sk["absenceNotMeasured"] == ["c"]
    _strict(ba)
    _strict(sk)


@pytest.mark.parametrize(
    "codes,keys",
    [
        ((0.1, 0.2), (0.1, 0.2)),
        ((22.4, 37.6), (22.4, 37.6)),
        ((22.4, 37.6), ("22.4", "37.6")),
        ((0.1 + 0.2, 0.7), (0.3, 0.7)),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_codes_match_their_keys_at_float32_precision(codes, keys, dtype):
    """Before: float32 0.1 is 0.10000000149011612 as a double and matched nothing."""
    from vfairness.preprocessing.bias_detection.representation import (
        calculate_representation_ratio,
    )
    from vfairness.vision import skew

    values = np.array([codes[0]] * 100 + [codes[1]] * 200, dtype=dtype)
    df = pd.DataFrame({"g": values})
    bench = {keys[0]: 0.5, keys[1]: 0.5}
    ctb = _ctb(df, bench)
    assert ctb["measurement_status"] == "measured"
    assert sorted(ctb["representation_ratios"].values()) == pytest.approx([2 / 3, 4 / 3])
    drb = _drb(df, bench).to_dict()
    assert sorted(drb["representation_ratios"].values()) == pytest.approx([2 / 3, 4 / 3])
    crr, _ = _quiet(calculate_representation_ratio, df, "g", keys[0], 0.5)
    assert crr["representation_ratio"] == pytest.approx(2 / 3)
    sk, _ = _quiet(skew, list(values), bench)
    assert sorted(v for v in sk["perGroup"].values()) == pytest.approx(
        sorted([np.log((1 / 3) / 0.5), np.log((2 / 3) / 0.5)]), abs=1e-4
    )


def test_control_distinct_codes_and_large_integers_stay_distinct():
    from vfairness._reference_shares import label_key

    assert label_key(0.1) != label_key(0.2)
    assert label_key(np.float32(0.1)) == label_key(0.1) == label_key("0.10") == "0.1"
    assert label_key(9007199254740993) != label_key(9007199254740992)
    assert label_key(1.0) == label_key("1") == label_key(True) == "1"
    assert label_key("Female", casefold=False) == "Female"


def test_ndkl_warns_rescaled_only_beside_a_value_it_returns():
    """Before: {'a': .5} warned "read as proportions of that total" beside its nan."""
    from vfairness.vision import ndkl

    ranking = ["a", "b"] * 4
    value, msgs = _quiet(ndkl, ranking, {"a": 0.5})
    assert np.isnan(float(value))
    assert not any("proportions of that total" in m for m in msgs)
    value, msgs = _quiet(ndkl, ranking, {"a": 50, "b": 50})
    assert float(value) == pytest.approx(float(ndkl(ranking, {"a": 0.5, "b": 0.5})))
    assert any("rescaled to proportions" in m for m in msgs)


def test_decimal_shares_and_int64_keys_leave_compare_to_benchmark_as_strict_json():
    df = pd.DataFrame({"g": pd.array([1] * 150 + [2] * 150 + [None] * 3, dtype="Int64")})
    out = _strict(_ctb(df, {1: decimal.Decimal("0.5"), 2: decimal.Decimal("0.5")}))
    assert out["actual_distribution"] == {"1": pytest.approx(0.5), "2": pytest.approx(0.5)}
    assert out["benchmark_distribution"] == {"1": pytest.approx(0.5), "2": pytest.approx(0.5)}


# ---------------------------------------------------------------------------
# 2. selection_diagnostics
# ---------------------------------------------------------------------------


def _selection_frame(sizes, lab_rate=None, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g, n in sizes.items():
        for _ in range(n):
            x = rng.normal()
            sel = rng.random() < (0.6 if lab_rate is None else lab_rate.get(g, 0.6))
            y = int(rng.random() < (0.7 if g in ("a", 1.0) else 0.45)) if sel else np.nan
            rows.append((g, int(sel), y, x))
    return pd.DataFrame(rows, columns=["g", "sel", "y", "x"])


def _select(df, **kw):
    from vfairness.preprocessing.bias_detection.selection import selection_diagnostics

    out, _ = _quiet(
        selection_diagnostics,
        df,
        protected_attributes=["g"],
        outcome="y",
        selected="sel",
        features=["x"],
        n_bootstrap=20,
        **kw,
    )
    return out


@pytest.mark.parametrize(
    "sizes,lab_rate,reason",
    [
        ({"a": 200, "b": 200}, {"a": 0.0}, "no labelled row"),
        ({"a": 200, "b": 200, "c": 200}, {"c": 0.0}, "no labelled row"),
        ({"a": 10, "b": 200}, None, "below min_group_size"),
    ],
)
def test_a_declared_reference_that_cannot_be_compared_is_not(sizes, lab_rate, reason):
    """Before: status measured with NaN differences, or a 10-row reference compared."""
    declared = "c" if "c" in sizes else "a"
    out = _select(_selection_frame(sizes, lab_rate), reference_groups={"g": declared})
    attr = out["attributes"]["g"]
    assert attr["status"] == "could_not_check" and out["status"] == "could_not_check"
    assert attr["differences"] == [] and attr["reference_group"] is None
    assert reason in attr["reason"] and repr(declared) in attr["reason"]
    _strict(out)


@pytest.mark.parametrize("declared", [1, "1", np.int64(1), 1.0])
def test_a_declared_reference_matches_float_codes_by_value(declared):
    df = _selection_frame({1.0: 200, 2.0: 200})
    out = _select(df, reference_groups={"g": declared})
    attr = out["attributes"]["g"]
    assert attr["status"] == "measured"
    assert attr["reference_group"] == "1.0" and attr["reference_basis"] == "declared"
    assert [d["group"] for d in attr["differences"]] == ["2.0"]
    _strict(out)


def test_control_a_declared_healthy_reference_and_the_default_still_measure():
    df = _selection_frame({"a": 200, "b": 200})
    declared = _select(df, reference_groups={"g": "b"})["attributes"]["g"]
    assert declared["status"] == "measured" and declared["reference_group"] == "b"
    assert declared["reference_basis"] == "declared"
    # The labelled difference is recomputed from the counts.
    sel = df[df["sel"] == 1]
    rate = sel.groupby("g")["y"].mean()
    assert declared["differences"][0]["labelled"]["value"] == pytest.approx(rate["a"] - rate["b"])
    default = _select(df)["attributes"]["g"]
    assert default["status"] == "measured" and default["reference_basis"] != "declared"


# ---------------------------------------------------------------------------
# 3. Adversarial probes
# ---------------------------------------------------------------------------

_BG = np.random.default_rng(0).normal(size=(400, 2))
_X = np.array([0.0, 0.0])


def _clean_boundary(X):
    return (np.asarray(X)[:, 0] > 0).astype(float)


def _scaffold(X):
    X = np.asarray(X)
    return (np.abs(X[:, 1] - X[:, 0]) < 0.5).astype(float)


def _three_probes(predict_fn, n, seed):
    from vfairness.evaluation.vfairness_metrics import explanation_diagnostics as ed
    from vfairness.xai.diagnostics.adversarial import (
        multi_seed_adversarial_probe,
        slack_adversarial_probe,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single = slack_adversarial_probe(
            predict_fn=predict_fn, x=_X, background=_BG, n_perturbations=n, seed=seed
        )
        multi = multi_seed_adversarial_probe(
            predict_fn=predict_fn,
            x=_X,
            background=_BG,
            n_perturbations=n,
            n_seeds=4,
            base_seed=100 * seed,
        )
        twin = ed.multi_seed_adversarial_probe(
            predict_fn, _X, _BG, n_perturbations=n, n_seeds=4, base_seed=100 * seed
        )
    return single, multi, twin


@pytest.mark.parametrize("n", [1, 2, 5, 10, 20, 49])
def test_below_the_minimum_a_flag_is_could_not_check_too(n):
    """Before: n=1 flagged the clean boundary model on every seed, 'Likely OOD-scaffolding'."""
    for seed in range(6):
        single, multi, twin = _three_probes(_clean_boundary, n, seed)
        assert single[0] is None and "COULD NOT CHECK" in single[1]
        assert multi.flag is None and twin.flag is None
        assert "either way" in multi.reason and "either way" in twin.reason


def test_at_the_minimum_the_clean_model_reads_clean_and_the_scaffold_flags():
    """The false-flag rate on the clean boundary model is 0 of 20 seed sets at n=50."""
    readings = [_three_probes(_clean_boundary, 50, seed) for seed in range(20)]
    assert all(s[0] is False and m.flag is False and t.flag is False for s, m, t in readings)
    single, multi, twin = _three_probes(_scaffold, 50, 0)
    assert single[0] is True and multi.flag is True and twin.flag is True


# ---------------------------------------------------------------------------
# 4. _json_boundary._null_for_json
# ---------------------------------------------------------------------------


def _alert_metadata(metadata):
    from vfairness.operations.cicd.monitor import AlertSeverity, DriftAlert, DriftType

    alert = DriftAlert(
        alert_id="a1",
        severity=list(AlertSeverity)[0],
        drift_type=list(DriftType)[0],
        metric_name="dpd",
        baseline_value=0.1,
        current_value=0.2,
        drift_magnitude=0.1,
        metadata=metadata,
    )
    return _strict(alert.to_dict())["metadata"]


def test_a_labelled_series_keeps_its_labels():
    """Before: {'B': 0.2, 'A': 0.9} as a Series left as [0.2, 0.9], groups gone."""
    rates = pd.DataFrame({"g": ["B", "A", "A", "B"], "y": [0.1, 0.8, 1.0, 0.3]}).groupby("g")["y"]
    md = _alert_metadata({"rates": rates.mean(), "counts": pd.Series({"B": 2, "A": np.int64(5)})})
    assert md["rates"] == {"A": pytest.approx(0.9), "B": pytest.approx(0.2)}
    assert md["counts"] == {"B": 2, "A": 5}
    multi = pd.Series([1.0, np.nan], index=pd.MultiIndex.from_tuples([("f", "black"), ("m", 1)]))
    assert _alert_metadata({"m": multi})["m"] == {'["f", "black"]': 1.0, '["m", 1]': None}
    repeated = pd.Series([1, 2], index=["x", "x"])
    assert _alert_metadata({"r": repeated})["r"] == [
        {"index": "x", "value": 1},
        {"index": "x", "value": 2},
    ]


def test_an_indexed_dataframe_keeps_its_index_as_a_field():
    frame = pd.DataFrame({"rate": [0.2, 0.9]}, index=pd.Index(["B", "A"], name="group"))
    assert _alert_metadata({"t": frame})["t"] == [
        {"group": "B", "rate": 0.2},
        {"group": "A", "rate": 0.9},
    ]
    unnamed = pd.DataFrame({"rate": [0.2]}, index=["B"])
    assert _alert_metadata({"t": unnamed})["t"] == [{"index": "B", "rate": 0.2}]
    clash = pd.DataFrame({"index": [7]}, index=["B"])
    assert _alert_metadata({"t": clash})["t"] == [{"index:index": "B", "index": 7}]


def test_control_unlabelled_containers_leave_as_before():
    md = _alert_metadata(
        {
            "ser": pd.Series([1.0, np.nan, 3.0]),
            "frame": pd.DataFrame({"a": [1, 2], "b": [np.nan, 0.5]}),
            "index": pd.Index(["x", "y"]),
        }
    )
    assert md == {
        "ser": [1.0, None, 3.0],
        "frame": [{"a": 1, "b": None}, {"a": 2, "b": 0.5}],
        "index": ["x", "y"],
    }


def test_the_other_types_become_strict_json_by_their_rules():
    """Before: each of these raised TypeError, so the alert could not be written."""
    metadata = {
        "decimal": decimal.Decimal("0.25"),
        "decimal_huge": decimal.Decimal("1E+400"),
        "interval": pd.Interval(0.0, 1.0, closed="left"),
        "td": datetime.timedelta(hours=2),
        "pd_td": pd.Timedelta("90s"),
        "np_td": np.timedelta64(5, "s"),
        "np_td_nat": np.timedelta64("NaT"),
        ("f", "black"): 0.3,
        frozenset({"b", "a"}): 1,
        decimal.Decimal("0.5"): "decimal key",
        datetime.timedelta(days=1): "timedelta key",
    }
    before = repr(metadata)
    md = _alert_metadata(metadata)
    assert repr(metadata) == before
    assert md["decimal"] == pytest.approx(0.25) and md["decimal_huge"] == "1E+400"
    assert md["interval"] == {"left": 0.0, "right": 1.0, "closed": "left"}
    assert md["td"] == "P0DT2H0M0S" and md["pd_td"] == "P0DT0H1M30S"
    assert md["np_td"] == "P0DT0H0M5S" and md["np_td_nat"] is None
    assert md['["f", "black"]'] == pytest.approx(0.3)
    assert md['["a", "b"]'] == 1
    assert md["0.5"] == "decimal key" and md["P1DT0H0M0S"] == "timedelta key"


def test_keys_written_as_one_text_are_all_kept():
    """Before: {nan: 1, nan: 2} left as {'nan': 2}; {1: .., '1': ..} as one key."""
    md = _alert_metadata({float("nan"): 1, np.float64("nan"): 2, 1: "a", "1": "b"})
    assert md == {"nan": 1, "nan (2)": 2, "1": "a", "1 (2)": "b"}


# ---------------------------------------------------------------------------
# 5. Thresholds
# ---------------------------------------------------------------------------


def _region(*args, **kw):
    from vfairness.post_processing.threshold_optimization.analyzer import FeasibleRegion

    return FeasibleRegion(*args, **kw)


def _report(region, optimal=None):
    from vfairness.post_processing.threshold_optimization.analyzer import (
        ThresholdAnalysisReport,
    )

    return ThresholdAnalysisReport(
        threshold_results=[],
        optimal_thresholds=optimal or {},
        feasible_regions={"demographic_parity": region},
        recommendations=[],
    )


@pytest.mark.parametrize(
    "args,kw",
    [
        ((0.8, 0.2), {}),
        ((0.8, 0.2), {"assessed": True}),
        ((0.2, 0.8), {"n_searched": 10, "n_not_assessed": 10}),
        ((None, None), {"n_searched": 10, "n_not_assessed": 3}),
        ((None, None), {"n_searched": 10, "n_not_assessed": 3, "assessed": True}),
    ],
)
def test_no_region_and_a_partial_search_are_not_assessed(args, kw):
    """Before: (0.8, 0.2) 'feasible', printed '[0.800, 0.200]'; a partial search 'infeasible'."""
    region = _region(*args, **kw)
    assert region.status == "not_assessed"
    report = _report(region)
    text = report.summary()
    assert "NOT ASSESSED" in text and "No feasible region found" not in text
    assert "[0.800, 0.200]" not in text
    d = _strict(report.to_dict())["feasible_regions"]["demographic_parity"]
    assert d["status"] == "not_assessed" and d["not_assessed_reason"]
    if kw.get("n_not_assessed") == 3:
        assert "3 of the 10 searched thresholds could not be checked" in text


@pytest.mark.parametrize(
    "args,kw,status",
    [
        ((0.2, 0.8), {}, "feasible"),
        ((0.3, 0.3), {}, "feasible"),
        ((0.2, 0.8), {"n_searched": 10, "n_not_assessed": 3}, "feasible"),
        ((None, None), {"n_searched": 10, "n_not_assessed": 0}, "infeasible"),
    ],
)
def test_control_measured_regions_keep_their_status(args, kw, status):
    assert _region(*args, **kw).status == status


def _no_positive_in_b():
    rng = np.random.default_rng(4)
    n = 400
    g = np.array(["A", "B"] * (n // 2))
    y_true = rng.integers(0, 2, n)
    y_prob = np.clip(rng.normal(0.5, 0.2, n) + 0.1 * (g == "A"), 0, 1)
    y_true[g == "B"] = 0
    return y_true, y_prob, g


def test_a_partial_search_from_real_data_is_not_a_recommendation_to_change_the_rule():
    """Before: 26 of 100 thresholds unchecked, the only candidates, and the report
    said 'No single threshold can satisfy: equalized_odds'."""
    from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalyzer
    from vfairness.post_processing.threshold_optimization.constraints import (
        compute_constraint_violation,
    )

    y_true, y_prob, g = _no_positive_in_b()
    analyzer = ThresholdAnalyzer(y_true, y_prob, g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = analyzer.full_analysis(constraints=["equalized_odds", "demographic_parity"])
        # The unchecked count, recomputed on the same grid.
        unchecked = sum(
            compute_constraint_violation(
                y_true, (y_prob >= t).astype(int), g, constraint="equalized_odds", tolerance=0.05
            ).is_satisfied
            is None
            for t in np.linspace(0.01, 0.99, 100)
        )
        explanation = analyzer.get_explanation(report)
    assert 0 < unchecked < 100
    region = report.feasible_regions["equalized_odds"]
    assert region.status == "not_assessed" and region.n_not_assessed == unchecked
    joined = " ".join(report.recommendations)
    assert "No single threshold can satisfy" not in joined
    assert f"{unchecked} of the 100 searched thresholds could not be checked" in joined
    assert "equalized_odds: No feasible region found" not in report.summary()
    assert f"{unchecked} of the 100" in explanation.summary
    d = _strict(report.to_dict())["feasible_regions"]
    assert d["equalized_odds"]["status"] == "not_assessed"
    # Control: the measurable constraint on the same data is still measured.
    assert d["demographic_parity"]["status"] == "feasible"


@pytest.mark.parametrize(
    "flag,expected",
    [
        (False, False),
        (np.False_, False),
        (0, False),
        (0.0, False),
        ("False", False),
        ("false", False),
        (np.array(False), False),
        (True, True),
        (np.True_, True),
        (1, True),
        ("True", True),
        (None, None),
        (float("nan"), None),
        (np.float32("nan"), None),
        (pd.NA, None),
        ("", None),
    ],
)
def test_every_reader_reads_the_contiguous_flag_through_one_helper(flag, expected):
    """Before: NaN and 'False' were exported as true, None printed 'measured as
    violating', 'False' read as one range in the explanation, pd.NA raised."""
    from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalyzer

    region = _region(0.01, 0.99, assessed=True, n_searched=100, n_feasible=27, contiguous=flag)
    report = _report(region)
    d = _strict(report.to_dict())["feasible_regions"]["demographic_parity"]
    assert d["contiguous"] is expected
    text = report.summary()
    explanation = ThresholdAnalyzer.__new__(ThresholdAnalyzer).get_explanation(report).summary
    assert ("measured as violating" in text) is (expected is False)
    assert ("NOT ONE RANGE" in explanation) is (expected is False)
    assert ("NOT KNOWN" in text) is (expected is None)
    assert ("[0.010, 0.990]" in text) is (expected is True)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), np.float32("nan")])
def test_an_unmeasured_best_threshold_prints_not_measured(bad):
    """Before: 'Best for accuracy: nan'."""
    text = _report(
        _region(0.2, 0.8), {"demographic_parity": {"accuracy": bad, "f1": 0.42}}
    ).summary()
    assert "Best for accuracy: NOT MEASURED" in text and ": nan" not in text
    assert "Best for f1: 0.420" in text
