"""Fixes and pins of the R-02 re-audit (2026-11-30).

The second examiner of batch R-02 overturned four grades:

* ``_statistics.StatisticalResult`` (SEMI-PROVEN): the NaN-null guard of
  ``is_significant`` was reachable from ``compute_metric_with_ci(...,
  null_value=nan)`` and no test held it.
* ``small_groups.pooled_group_rates`` (DEFECT OPEN): ``int()`` truncated a
  fractional count and the truncated pair was published as measured.
* ``absent_attributes.bias_aware_clustering`` and ``attribute_free_scan``
  (DEFECT OPEN): rows with no decision were dropped with no count and no
  warning; with the adverse decisions of a pocket unrecorded, the region found
  on the full data vanished and the scan read "0 region(s) served worse".

Plus pins for to_dict fields and guards the examiner found unpinned, the
selection-rate refusal worded for an error rate, and a numeric row id admitted
as a similarity feature.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.audio import fleurs_references
from vfairness.evaluation.vfairness_metrics import demographic_parity_difference
from vfairness.evaluation.vfairness_metrics._statistics import (
    IntervalType,
    StatisticalResult,
    compute_metric_with_ci,
)
from vfairness.evaluation.vfairness_metrics.individual import (
    knn_consistency,
    similarity_columns,
    situation_testing,
)
from vfairness.evaluation.vfairness_metrics.small_groups import pooled_group_rates
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection.absent_attributes import (
    attribute_free_scan,
    bias_aware_clustering,
)
from vfairness.preprocessing.bias_detection.historical import detect_historical_patterns
from vfairness.preprocessing.bias_detection.remedy import group_finding_records
from vfairness.preprocessing.bias_detection.representation import detect_representation_bias
from vfairness.preprocessing.bias_detection.statistical import analyze_statistical_disparities

# ---------------------------------------------------------------------------
# 1. StatisticalResult.is_significant: a NaN null is never "significant"
# ---------------------------------------------------------------------------


def _rate_data(seed: int, n: int, rate_a: float, rate_b: float):
    rng = np.random.default_rng(seed)
    s = rng.choice(["A", "B"], n)
    y = rng.integers(0, 2, n)
    p = np.where(s == "A", rng.random(n) < rate_a, rng.random(n) < rate_b).astype(int)
    return y, p, s


@pytest.mark.parametrize("method", ["auto", "bootstrap"])
@pytest.mark.parametrize("seed, n, rate_a, rate_b", [(0, 400, 0.8, 0.3), (7, 900, 0.25, 0.6)])
def test_a_nan_null_never_reads_significant(method, seed, n, rate_a, rate_b):
    y, p, s = _rate_data(seed, n, rate_a, rate_b)
    kw = dict(n_bootstrap=200, random_state=0, method=method)
    nan_null = compute_metric_with_ci(
        demographic_parity_difference, y, p, s, null_value=float("nan"), **kw
    )
    # The interval is real and far from 0, so the only thing that keeps the
    # flag from True is the NaN null: `not (lo <= nan <= hi)` is True. Since the
    # leftovers wave a NaN null reads None (could not check), never False.
    assert math.isfinite(nan_null.lower_bound) and math.isfinite(nan_null.upper_bound)
    assert nan_null.lower_bound > 0.0
    assert math.isnan(nan_null.null_value)
    assert nan_null.is_significant is None
    assert nan_null.to_dict()["is_significant"] is None

    # Healthy control: the same data against the stated parity null is significant.
    zero_null = compute_metric_with_ci(demographic_parity_difference, y, p, s, **kw)
    assert zero_null.null_value == pytest.approx(0.0)
    assert zero_null.is_significant is True
    assert zero_null.to_dict()["is_significant"] is True


@pytest.mark.parametrize("null", [float("nan"), np.float64("nan"), np.float32("nan")])
def test_a_result_built_with_a_nan_null_is_not_significant(null):
    res = StatisticalResult(
        point_estimate=0.2,
        lower_bound=0.1,
        upper_bound=0.3,
        interval_type=IntervalType.CONFIDENCE,
        null_value=null,
    )
    assert res.is_significant is None
    control = StatisticalResult(
        point_estimate=0.2,
        lower_bound=0.1,
        upper_bound=0.3,
        interval_type=IntervalType.CONFIDENCE,
        null_value=0.0,
    )
    assert control.is_significant is True


# ---------------------------------------------------------------------------
# 2. pooled_group_rates: a fractional count is refused, never truncated
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cell_a",
    [(2.5, 10), (9.9, 10.9), (0.6, 0.9), (3, 10.5), (np.float64(4.2), 10), (float("inf"), 10)],
    ids=["events-2.5", "both-fractional", "both-under-one", "n-fractional", "np-float", "inf"],
)
@pytest.mark.parametrize("shape", ["mapping", "records", "frame"])
def test_pooled_rates_refuse_a_count_that_is_not_a_whole_number(cell_a, shape):
    pairs = {"a": cell_a, "b": (3, 10), "c": (4, 10), "d": (5, 10)}
    if shape == "mapping":
        counts = pairs
    elif shape == "records":
        counts = [{"cell": k, "events": e, "n": n} for k, (e, n) in pairs.items()]
    else:
        counts = pd.DataFrame([{"cell": k, "events": e, "n": n} for k, (e, n) in pairs.items()])
    with pytest.raises(ConfigurationError, match="not counts") as info:
        pooled_group_rates(counts)
    assert "cell 'a'" in str(info.value)
    assert "whole number" in str(info.value)


@pytest.mark.parametrize("shape", ["mapping", "frame"])
def test_pooled_rates_still_read_whole_counts_stored_as_floats(shape):
    pairs = {"a": (2.0, 10.0), "b": (np.int64(3), np.int64(10)), "c": (4, 10), "d": (5.0, 12.0)}
    if shape == "mapping":
        counts = pairs
    else:
        counts = pd.DataFrame([{"cell": k, "events": e, "n": n} for k, (e, n) in pairs.items()])
    res = pooled_group_rates(counts)
    assert res["status"] == "measured"
    by = {c["cell"]: c for c in res["cells"]}
    for k, (e, n) in pairs.items():
        assert by[k]["events"] == int(e) and by[k]["n"] == int(n)
        assert by[k]["raw_rate"] == pytest.approx(float(e) / float(n))


# ---------------------------------------------------------------------------
# 3 and 4. Absent attributes: rows with no decision are counted and disclosed
# ---------------------------------------------------------------------------


def _pocket_frame(seed: int = 0, n: int = 4000) -> pd.DataFrame:
    """Two features; a pocket (x1 and x2 above 0.8) decided favourably 30% vs 70%."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    pocket = (df["x1"] > 0.8) & (df["x2"] > 0.8)
    df["decision"] = np.where(pocket, rng.random(n) < 0.3, rng.random(n) < 0.7).astype(float)
    return df


@pytest.fixture(scope="module")
def pocket() -> pd.DataFrame:
    return _pocket_frame()


@pytest.fixture(scope="module")
def pocket_hidden(pocket) -> pd.DataFrame:
    """The pocket's adverse decisions unrecorded (NaN): the finding is in the missing rows."""
    df = pocket.copy()
    inside = (df["x1"] > 0.8) & (df["x2"] > 0.8)
    df.loc[inside & (df["decision"] == 0.0), "decision"] = np.nan
    return df


def _left_out_warnings(caught) -> list:
    return [str(w.message) for w in caught if "left out" in str(w.message)]


def test_clustering_counts_and_discloses_rows_with_no_decision(pocket):
    rng = np.random.default_rng(3)
    df = pocket.copy()
    df.loc[rng.random(len(df)) < 0.5, "decision"] = np.nan
    n_missing = int(df["decision"].isna().sum())
    assert 1500 < n_missing < 2500
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = bias_aware_clustering(df, prediction="decision")
    assert res["status"] == "measured"
    assert res["n_rows"] == len(df)
    assert res["n_rows_without_metric"] == n_missing
    split = res["split"]
    assert split["search_rows"] + split["test_rows"] == len(df) - n_missing
    assert f"{n_missing} row(s) with no value in 'decision' were left out" in res["reason"]
    assert any(f"{n_missing} of {len(df)} row(s)" in lim for lim in res["limits"])
    msgs = _left_out_warnings(caught)
    assert msgs and str(n_missing) in msgs[0]
    json.dumps(res, allow_nan=False, default=str)


def test_clustering_with_every_decision_recorded_reports_none_left_out(pocket):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = bias_aware_clustering(pocket, prediction="decision")
    assert res["status"] == "measured"
    assert res["n_rows_without_metric"] == 0
    assert res["split"]["search_rows"] + res["split"]["test_rows"] == len(pocket)
    assert "left out" not in res["reason"]
    assert not _left_out_warnings(caught)


def test_clustering_counts_rows_with_no_label_for_an_error_rate(pocket):
    rng = np.random.default_rng(5)
    df = pocket.copy()
    df["label"] = (rng.random(len(df)) < 0.6).astype(float)
    df.loc[:299, "label"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = bias_aware_clustering(df, "label", prediction="decision", rate="error")
    assert res["n_rows_without_metric"] == 300
    assert "'decision' or 'label'" in res["reason"]


@pytest.mark.parametrize("value", [1.0, 0.0, "yes"])
def test_a_constant_decision_is_refused_in_selection_words(pocket, value):
    res = bias_aware_clustering(pocket.assign(decision=value), prediction="decision")
    assert res["status"] == "could_not_check"
    assert "a selection rate needs a two-valued decision" in res["reason"]
    assert "error rate" not in res["reason"]


def test_a_constant_decision_for_an_error_rate_keeps_the_error_wording(pocket):
    df = pocket.assign(decision=1.0, label=(np.arange(len(pocket)) % 2).astype(float))
    res = bias_aware_clustering(df, "label", prediction="decision", rate="error")
    assert res["status"] == "could_not_check"
    assert "error rate" in res["reason"]


@pytest.mark.parametrize("methods", [("subgroups",), ("clustering",), ("subgroups", "clustering")])
def test_scan_says_when_missing_decisions_concentrate_where_a_finding_hides(
    pocket, pocket_hidden, methods
):
    # Healthy control: on the full data the pocket is found by the subgroup
    # search, and nothing is missing.
    if "subgroups" in methods:
        full = attribute_free_scan(pocket, prediction="decision", methods=methods)
        assert full["status"] == "measured" and full["n_regions"] >= 1
        assert full["rows_without_metric"]["n_rows_without_metric"] == 0
        assert full["rows_without_metric"]["check"] == "not_needed"

    n_missing = int(pocket_hidden["decision"].isna().sum())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = attribute_free_scan(pocket_hidden, prediction="decision", methods=methods)
    assert res["status"] == "measured"
    miss = res["rows_without_metric"]
    assert miss["n_rows"] == len(pocket_hidden)
    assert miss["n_rows_without_metric"] == n_missing
    assert miss["check"] == "measured"
    assert miss["concentrated"] is True
    assert miss["regions"]
    # The region where decisions are missing is the high-x1, high-x2 corner.
    top = miss["regions"][0]
    assert top["share_missing"] > top["share_missing_rest"]
    means = {p["feature"]: p for p in top["profile"] if p["kind"] == "numeric"}
    assert any(means[f]["region_mean"] > means[f]["overall_mean"] for f in means)
    # The zero is not reported as clean.
    assert res["n_regions"] == 0
    assert "not a clean result" in res["reason"]
    assert f"{n_missing} of {len(pocket_hidden)} row(s)" in res["reason"]
    assert any("not a clean result" in lim for lim in res["limits"])
    assert any("concentrate" in m for m in _left_out_warnings(caught))
    json.dumps(res, allow_nan=False, default=str)


def test_scan_reads_decisions_missing_at_random_as_not_concentrated(pocket):
    rng = np.random.default_rng(11)
    df = pocket.copy()
    df.loc[rng.random(len(df)) < 0.3, "decision"] = np.nan
    n_missing = int(df["decision"].isna().sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = attribute_free_scan(df, prediction="decision", methods=("subgroups",))
    miss = res["rows_without_metric"]
    assert miss["n_rows_without_metric"] == n_missing
    assert miss["check"] == "measured"
    assert miss["concentrated"] is False and miss["regions"] == []
    assert f"{n_missing} of {len(df)} row(s)" in res["reason"]
    assert "not a clean result" not in res["reason"]


def test_scan_reads_the_outcome_column_the_same_way(pocket_hidden):
    # The decision read as the outcome (no prediction column): same disclosure.
    df = pocket_hidden.rename(columns={"decision": "approved"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = attribute_free_scan(df, "approved", methods=("clustering",))
    miss = res["rows_without_metric"]
    assert miss["columns"] == "'approved'"
    assert miss["n_rows_without_metric"] == int(df["approved"].isna().sum())
    assert miss["concentrated"] is True


def test_scan_that_ran_no_method_has_no_missing_block(pocket):
    res = attribute_free_scan(pocket.assign(decision=1.0), prediction="decision")
    assert res["status"] == "could_not_check"
    assert res["rows_without_metric"] is None


# ---------------------------------------------------------------------------
# similarity_columns: a numeric row id is not a similarity feature
# ---------------------------------------------------------------------------


def _people(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.normal(50, 10, n)
    return pd.DataFrame(
        {
            "row_id": rng.permutation(n) + 1000,
            "seq": np.arange(n) * 2 + 1,
            "department_id": rng.integers(1, 6, n),
            "salary": np.sort(rng.integers(20000, 90000, n)),
            "income": income,
            "race": rng.choice(["A", "B"], n),
            "decision": (income + rng.normal(0, 3, n) > 50).astype(int),
        }
    )


def test_similarity_columns_leave_a_row_id_and_a_row_number_out():
    df = _people()
    spec = dict((c, k) for k, c in similarity_columns(df, ["race", "decision"]))
    assert "row_id" not in spec and "seq" not in spec
    # Controls: a five-level department id is a category, a sorted salary that
    # does not step evenly and a real numeric feature stay in.
    assert spec["department_id"] in ("num", "cat")
    assert spec["salary"] == "num" and spec["income"] == "num"


def test_knn_consistency_names_the_identifiers_it_left_out_and_reads_as_without_them():
    df = _people()
    with_ids = knn_consistency(df, df["decision"], ["race"], exclude=["decision"])
    assert with_ids["available"] is True
    assert "row_id" not in with_ids["features_used"]
    assert set(with_ids["identifier_columns"]) == {"row_id", "seq"}
    assert all("identifier" in r for r in with_ids["identifier_columns"].values())
    without = knn_consistency(
        df.drop(columns=["row_id", "seq"]), df["decision"], ["race"], exclude=["decision"]
    )
    assert without["identifier_columns"] == {}
    assert with_ids["features_used"] == without["features_used"]
    assert with_ids["consistency"] == pytest.approx(without["consistency"], abs=1e-12)


def test_knn_consistency_judges_a_row_number_before_dropping_rows_without_a_decision():
    df = _people()
    decisions = df["decision"].to_numpy(dtype=float, copy=True)
    decisions[::7] = np.nan  # the row number now has gaps among the kept rows
    res = knn_consistency(df, decisions, ["race"], exclude=["decision"])
    assert "seq" in res["identifier_columns"]
    assert "seq" not in res["features_used"]


def test_situation_testing_names_the_identifiers_it_left_out():
    df = _people()
    res = situation_testing(df, df["decision"], "race", exclude=["decision"], n_resamples=50)
    assert "row_id" not in res["features_used"]
    assert "row_id" in res["identifier_columns"]


# ---------------------------------------------------------------------------
# to_dict fields that were unpinned at the boundary
# ---------------------------------------------------------------------------


def test_historical_to_dict_carries_evidence_kind():
    rng = np.random.default_rng(0)
    indep = pd.DataFrame(
        {
            "zip_code": rng.choice(["10001", "10002", "10003"], 400),
            "race": rng.choice(["A", "B"], 400),
        }
    )
    tied = pd.DataFrame(
        {"zip_code": np.repeat(["10001", "10002"], 200), "race": np.repeat(["A", "B"], 200)}
    )
    kinds = {}
    for name, df in (("indep", indep), ("tied", tied)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = [r for r in detect_historical_patterns(df, protected_attributes=["race"])]
        zip_res = [r for r in res if r.feature == "zip_code"][0]
        d = zip_res.to_dict()
        assert d["evidence_kind"] == zip_res.evidence_kind
        kinds[name] = d["evidence_kind"]
    assert kinds == {"indep": "name_prior", "tied": "measured_association"}


def test_representation_to_dict_carries_the_three_state_significance():
    rng = np.random.default_rng(0)
    bm = {"White": 0.6, "Black": 0.3, "Asian": 0.1}
    healthy = pd.DataFrame({"race": rng.choice(list(bm), 600, p=list(bm.values()))})
    skew = pd.DataFrame({"race": ["White"] * 500 + ["Black"] * 90 + ["Asian"] * 10})
    seen = []
    for df, kw in (
        (healthy, {"benchmarks": {"race": bm}}),
        (skew, {"benchmarks": {"race": bm}}),
        (skew, {}),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rs = detect_representation_bias(df, ["race"], **kw)
        r = (rs if isinstance(rs, list) else [rs])[0]
        d = r.to_dict()
        assert "chi_squared_significant" in d
        assert d["chi_squared_significant"] is r.chi_squared_significant
        seen.append(d["chi_squared_significant"])
    assert seen == [False, True, None]


def test_statistical_to_dict_carries_why_the_direction_is_not_determined():
    rng = np.random.default_rng(0)
    n = 600
    race = rng.choice(["A", "B"], n)
    y = np.where(race == "A", rng.random(n) < 0.7, rng.random(n) < 0.3)
    df = pd.DataFrame({"race": race, "y": np.where(y, "X", "Z")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (res,) = analyze_statistical_disparities(df, ["race"], outcome_columns=["y"])
    d = res.to_dict()
    assert d["disadvantaged_group"] is None
    assert d["direction_not_determined_reason"] == res.direction_not_determined_reason
    assert "favourable" in d["direction_not_determined_reason"]
    # Control: with 1/0 labels the direction is read and no reason is given.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (ctl,) = analyze_statistical_disparities(
            df.assign(y=y.astype(int)), ["race"], outcome_columns=["y"]
        )
    assert ctl.to_dict()["direction_not_determined_reason"] is None
    assert ctl.to_dict()["disadvantaged_group"] == "B"


# ---------------------------------------------------------------------------
# fleurs: only accept_licence=True fetches
# ---------------------------------------------------------------------------

_TSV = (
    "1855\ta.wav\tErster Satz.\terster satz\te r s t\t48000\tMALE\n"
    "1856\tb.wav\tZweiter Satz.\tzweiter satz\tz w e i\t32000\tFEMALE\n"
)


@pytest.mark.parametrize("accepted", ["yes", "True", 1, 1.0, np.bool_(True), [True]])
def test_fleurs_fetches_nothing_unless_the_licence_is_accepted_with_true(accepted, tmp_path):
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return _TSV.encode("utf-8")

    res = fleurs_references("de_de", accept_licence=accepted, cache_dir=str(tmp_path), fetch=fetch)
    assert res["status"] == "not_loaded" and "accept_licence=True" in res["reason"]
    assert calls == []
    # Control: True itself fetches and loads.
    ok = fleurs_references("de_de", accept_licence=True, cache_dir=str(tmp_path), fetch=fetch)
    assert ok["status"] == "loaded" and ok["n_rows"] == 2 and len(calls) == 1


# ---------------------------------------------------------------------------
# remedy grouping: a shortfall with no child is not a group
# ---------------------------------------------------------------------------


def test_a_shortfall_with_no_finding_on_its_attribute_stands_alone():
    findings = [
        {"id": "r1", "kind": "representation_under", "attribute": "gender"},
        {"id": "d1", "kind": "disparity_outcome", "attribute": "age"},
    ]
    out = group_finding_records(findings, "decision")
    assert out["groups"] == []
    assert out["place"]["r1"] == {"group_id": "single:r1", "role": "single", "parent_id": None}
    assert out["place"]["d1"]["role"] == "single"
    # Control: a finding on the shortfall's attribute makes it a parent.
    findings.append({"id": "d2", "kind": "disparity_outcome", "attribute": "gender"})
    grouped = group_finding_records(findings, "decision")
    assert [g["parent"] for g in grouped["groups"]] == ["r1"]
    assert grouped["groups"][0]["children"] == ["d2"]
    assert grouped["place"]["d1"]["role"] == "single"
