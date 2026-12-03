"""P2-08 fix wave: the bias-detection findings the second examiner proved.

Three patterns recur and each is fixed at its source:

* a threshold, level or floor that is NaN or out of range is refused with
  ``_statistics.validate_parameter`` / ``validate_alpha`` instead of turning
  every comparison False and publishing a clean verdict;
* a small or constant group is not read as certainty (a 3-row group cut to one
  row by a sample, a 6-row group with one outcome), and a group left out of a
  reading is named;
* a two-value code that is not 0/1 or false/true carries no direction:
  ``_favourable.resolve_favourable_label`` asks for ``favourable_values``
  instead of assuming 1 is favourable, and ``detect_temporal_drift`` takes no
  selection rate from it.

One block per audited unit, each with a healthy control that proves real data
is still measured.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness._favourable import resolve_favourable_label
from vfairness.exceptions import ConfigurationError
from vfairness.operations.pulse.regulatory import _ll144_bounds
from vfairness.preprocessing.bias_detection import subgroups as SG
from vfairness.preprocessing.bias_detection.detector import BiasDetector
from vfairness.preprocessing.bias_detection.historical import check_geographic_redlining_risk
from vfairness.preprocessing.bias_detection.label_choice import label_choice_test
from vfairness.preprocessing.bias_detection.label_noise import groupwise_label_noise
from vfairness.preprocessing.bias_detection.linear_proxy import linear_proxy_use
from vfairness.preprocessing.bias_detection.model_error import model_error_by_group
from vfairness.preprocessing.bias_detection.proxy_use import assess_proxy_use
from vfairness.preprocessing.bias_detection.rank_intervals import rank_intervals
from vfairness.preprocessing.bias_detection.remedy import group_findings
from vfairness.preprocessing.bias_detection.representation import calculate_representation_ratio
from vfairness.preprocessing.bias_detection.selection import selection_diagnostics
from vfairness.preprocessing.bias_detection.statistical import (
    detect_temporal_drift,
    missing_demographic_bounds,
)

NAN = float("nan")

pytestmark = pytest.mark.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# _favourable.resolve_favourable_label: a code is read only against its opposite


@pytest.mark.parametrize("labels", [[1, 2], [2, 1], [-1, 1], ["1", "2"], [1.0, 2.0]])
def test_a_two_value_code_other_than_zero_one_has_no_assumed_direction(labels):
    fav, basis, reason = resolve_favourable_label(labels, "y")
    assert fav is None and basis is None
    assert "favourable_values" in reason


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([0, 1], 1),
        ([1, 0], 1),
        ([0.0, 1.0], 1.0),
        ([True, False], True),
        (["0", "1"], "1"),
        (["approved", "denied"], "approved"),
        (["no", "yes"], "yes"),
    ],
)
def test_self_describing_labels_keep_their_assumed_direction(labels, expected):
    fav, basis, reason = resolve_favourable_label(labels, "y")
    assert fav == expected and reason is None
    assert basis.startswith("assumed")


def test_a_declared_code_still_decides_it():
    assert resolve_favourable_label([1, 2], "y", {"y": 2})[:2] == (2, "declared")
    assert resolve_favourable_label([-1, 1], "y", {"y": -1})[:2] == (-1, "declared")


def _cell_frame(seed=5, n=6000):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "sex": rng.choice(["F", "M"], n),
            "eth": rng.choice(["X", "Y"], n),
            "region": rng.choice(["n", "s", "e"], n),
        }
    )
    p = np.where((d.sex == "F") & (d.eth == "Y") & (d.region == "s"), 0.2, 0.5)
    d["y"] = (rng.random(n) < p).astype(int)
    return d


def _confirmed(res):
    return [s["rule"] for s in res.get("subgroups", []) if s["stage"] == "confirmed"]


def test_scan_subgroups_no_longer_inverts_a_one_two_code():
    d = _cell_frame()
    planted = "sex=F & eth=Y & region=s"
    control = SG.scan_subgroups(d, "y", protected_attributes=["sex", "eth"])
    assert control["status"] == "measured" and planted in _confirmed(control)
    # 2 is the approval here. Read with 1 favourable, the harm direction turned
    # over and the cells with the HIGHEST approval rate were the ones confirmed.
    coded = d.assign(y=d.y + 1)
    refused = SG.scan_subgroups(coded, "y", protected_attributes=["sex", "eth"])
    assert refused["status"] == "could_not_check"
    assert "favourable_values" in refused["reason"]
    declared = SG.scan_subgroups(
        coded, "y", protected_attributes=["sex", "eth"], favourable_values={"y": 2}
    )
    assert declared["direction_basis"] == "declared"
    assert _confirmed(declared) == _confirmed(control)


# ---------------------------------------------------------------------------
# historical.check_geographic_redlining_risk


def _zip_frame():
    rng = np.random.default_rng(1)
    zips = np.repeat([f"z{i}" for i in range(6)], 40)
    df = pd.DataFrame(
        {
            "zip": zips,
            "y": (rng.random(240) < 0.5).astype(int),
            "race": rng.choice(["a", "b"], 240),
        }
    )
    gap = df.copy()
    gap.loc[gap.zip == "z0", "y"] = 0
    gap.loc[gap.zip == "z1", "y"] = 1
    seg = df.copy()
    seg["race"] = np.where(seg.zip.isin(["z0", "z1", "z2"]), "a", "b")
    return df, gap, seg


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gap_threshold": NAN},
        {"gap_threshold": float("inf")},
        {"gap_threshold": -1},
        {"association_threshold": NAN},
        {"association_threshold": 1.5},
        {"alpha": NAN},
        {"alpha": 0},
        {"alpha": 2},
        {"min_unit_size": NAN},
        {"shrinkage_strength": NAN},
        {"shrinkage_strength": -40},
        {"n_permutations": -5},
    ],
    ids=lambda kw: f"{next(iter(kw))}={next(iter(kw.values()))}",
)
def test_redlining_refuses_a_setting_that_turns_every_comparison_false(kwargs):
    _, gap, seg = _zip_frame()
    with pytest.raises(ConfigurationError, match=next(iter(kwargs))):
        check_geographic_redlining_risk(gap, "zip", "y", "race", **kwargs)


def test_redlining_control_still_finds_the_planted_gap_and_association():
    _, gap, seg = _zip_frame()
    res = check_geographic_redlining_risk(gap, "zip", "y")
    # Shrunk gap of z0 against the overall mean, recomputed: k = min_unit_size = 20.
    overall = gap.y.mean()
    shrunk = (40 * 0.0 + 20 * overall) / 60
    assert res["outcome_analysis"]["max_abs_gap_vs_reference"] == pytest.approx(
        max(abs(shrunk - overall), abs((40 * 1.0 + 20 * overall) / 60 - overall)), abs=1e-3
    )
    assert any("outcome disparity" in f for f in res["findings"])
    assert res["redlining_risk_score"] == pytest.approx(0.4)
    assoc = check_geographic_redlining_risk(seg, "zip", demographic_column="race")
    assert "demographic_association" not in [
        e["component"] for e in assoc["components_not_assessed"]
    ]
    assert assoc["redlining_risk_score"] == pytest.approx(0.3)


def test_redlining_without_a_permutation_p_value_leaves_a_strong_association_undecided():
    flat, _, seg = _zip_frame()
    res = check_geographic_redlining_risk(seg, "zip", demographic_column="race", n_permutations=0)
    not_assessed = [e["component"] for e in res["components_not_assessed"]]
    assert "demographic_association" in not_assessed
    assert res["findings"] == [] or all("associated" not in f for f in res["findings"])
    # Below the threshold no p-value could make it a finding: that is assessed.
    weak = check_geographic_redlining_risk(flat, "zip", demographic_column="race", n_permutations=0)
    assert "demographic_association" not in [
        e["component"] for e in weak["components_not_assessed"]
    ]


def test_redlining_counts_rows_with_a_unit_and_no_outcome():
    flat, _, _ = _zip_frame()
    extra = pd.DataFrame({"zip": ["z2"] * 240, "y": np.nan, "race": "a"})
    res = check_geographic_redlining_risk(pd.concat([flat, extra], ignore_index=True), "zip", "y")
    assert res["n_rows_with_no_outcome"] == 240
    assert any(
        e["component"] == "outcome_disparity"
        and "240 row(s) in units that were compared" in e["reason"]
        for e in res["components_partially_assessed"]
    )
    clean = check_geographic_redlining_risk(flat, "zip", "y")
    assert clean["n_rows_with_no_outcome"] == 0


def test_redlining_one_unit_result_is_strict_json():
    flat, _, _ = _zip_frame()
    res = check_geographic_redlining_risk(flat.assign(zip="z0"), "zip", "y")
    assert res["outcome_analysis"]["mean_by_geo_std"] is None
    json.dumps(res, allow_nan=False)


# ---------------------------------------------------------------------------
# label_choice.label_choice_test


def _label_choice_frame(gap=1.0, seed=0, n=4000):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n)
    score = rng.random(n)
    cond = score * 3 + np.where(g == "B", gap, 0.0) + rng.normal(0, 0.5, n)
    return pd.DataFrame({"g": g, "score": score, "cond": cond})


@pytest.mark.parametrize("alpha", [NAN, 0, -1, 2, 1, True, "0.05"])
def test_label_choice_refuses_an_alpha_that_is_not_a_probability(alpha):
    with pytest.raises(ConfigurationError, match="alpha"):
        label_choice_test(
            _label_choice_frame(),
            score="score",
            protected_attribute="g",
            construct_measure="cond",
            alpha=alpha,
        )


def test_label_choice_control_shows_the_planted_gap_and_not_a_null_one():
    def states(frame):
        res = label_choice_test(
            frame, score="score", protected_attribute="g", construct_measure="cond", alpha=0.05
        )
        return {c["group"]: c["state"] for c in res["comparisons"]}

    assert set(states(_label_choice_frame(gap=1.0)).values()) == {"gap_shown"}
    assert set(states(_label_choice_frame(gap=0.0, seed=3)).values()) == {"no_gap_shown"}


# ---------------------------------------------------------------------------
# label_noise.groupwise_label_noise


def _noise_frame(informative, seed=5, n=3000):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    y = (rng.random(n) < (1 / (1 + np.exp(-3 * x1)) if informative else 0.5)).astype(int)
    return pd.DataFrame(
        {"g": rng.choice(["A", "B"], n), "x1": x1, "x2": rng.normal(size=n), "y": y}
    )


@pytest.mark.parametrize("min_auc", [NAN, -1, 1.5, float("inf"), "0.6"])
def test_label_noise_refuses_an_auroc_floor_that_is_not_one(min_auc):
    with pytest.raises(ConfigurationError, match="min_auc"):
        groupwise_label_noise(
            _noise_frame(False), label="y", protected_attribute="g", min_auc=min_auc
        )


def test_label_noise_control_floor_refuses_noise_and_measures_signal():
    noise = groupwise_label_noise(_noise_frame(False), label="y", protected_attribute="g")
    assert noise["status"] == "could_not_check" and "AUROC" in noise["reason"]
    signal = groupwise_label_noise(_noise_frame(True), label="y", protected_attribute="g")
    assert signal["status"] == "measured"


# ---------------------------------------------------------------------------
# linear_proxy.linear_proxy_use


def _proxy_rows(n_rows):
    rng = np.random.default_rng(11)
    n = 3000
    z = rng.integers(0, 2, n)
    full = pd.DataFrame(
        {
            "z": z,
            "x1": z + rng.normal(0, 1.0, n),
            "x2": rng.normal(0, 1, n),
            "x3": rng.normal(0, 1, n),
        }
    )
    return full.sample(n_rows, random_state=2)


@pytest.mark.parametrize("min_rows", [NAN, 0, -3, float("inf"), "100"])
def test_linear_proxy_refuses_a_row_floor_that_is_not_one(min_rows):
    with pytest.raises(ConfigurationError, match="min_rows"):
        linear_proxy_use(_proxy_rows(30), "z", {"x2": 1.0, "x3": 0.5}, min_rows=min_rows)


def test_linear_proxy_control_floor_refuses_thirty_rows_and_a_lower_floor_runs():
    small = _proxy_rows(30)
    refused = linear_proxy_use(small, "z", {"x2": 1.0, "x3": 0.5}, n_bootstrap=100)
    assert refused["status"] == "could_not_check" and "at least 100" in refused["reason"]
    ran = linear_proxy_use(small, "z", {"x2": 1.0, "x3": 0.5}, n_bootstrap=100, min_rows=20)
    assert ran["status"] == "measured" and ran["n_rows"] == 30


# ---------------------------------------------------------------------------
# model_error.model_error_by_group


def _error_frame(sizes, accs, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for grp, k in sizes.items():
        y = rng.integers(0, 2, k)
        right = rng.random(k) < accs[grp]
        parts.append(pd.DataFrame({"g": grp, "y": y, "p": np.where(right, y, 1 - y)}))
    return pd.concat(parts, ignore_index=True)


def test_model_error_names_a_group_below_the_floor_instead_of_dropping_it():
    df = _error_frame({"A": 2000, "B": 2000, "C": 10}, {"A": 0.9, "B": 0.8, "C": 0.1})
    out = model_error_by_group(df, ["g"], "y", "p", n_bootstrap=200)
    entry = out["attributes"]["g"]
    assert entry["groups_below_minimum"] == {"C": 10}
    assert entry["n_in_groups_below_minimum"] == 10
    assert sorted(entry["groups"]) == ["A", "B"]
    eod = entry["equalized_odds_difference"]
    assert eod["groups_not_compared"] == ["C"] and "may be larger" in eod["scope"]
    assert entry["fpr_parity_difference"]["groups_not_compared"] == ["C"]
    assert entry["worst_group_accuracy"]["value"] is None
    assert "C: 10 rows" in entry["worst_group_accuracy"]["reason"]
    json.dumps(out)
    # Control: with C at the floor every group is compared and nothing is named.
    full = model_error_by_group(
        _error_frame({"A": 2000, "B": 2000, "C": 300}, {"A": 0.9, "B": 0.8, "C": 0.6}),
        ["g"],
        "y",
        "p",
        n_bootstrap=200,
    )["attributes"]["g"]
    assert full["groups_below_minimum"] == {} and sorted(full["groups"]) == ["A", "B", "C"]
    assert "groups_not_compared" not in full["equalized_odds_difference"]
    assert full["worst_group_accuracy"]["group"] == "C"


def test_model_error_refuses_to_grade_a_model_against_its_own_column():
    df = _error_frame({"A": 300, "B": 300}, {"A": 0.9, "B": 0.8})
    same = model_error_by_group(df, ["g"], "y", "y", n_bootstrap=200)
    assert same["status"] == "could_not_check" and "same column" in same["reason"]
    # Control: identical values in a separate column are a (perfect) model.
    copy = model_error_by_group(df.assign(y2=df.y), ["g"], "y", "y2", n_bootstrap=200)
    assert copy["status"] == "measured"
    assert copy["attributes"]["g"]["groups"]["A"]["accuracy"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# proxy_use.assess_proxy_use


def _proxy_use_frame(seed=7, n=750):
    rng = np.random.default_rng(seed)
    pu = pd.DataFrame({"race": rng.choice(["a", "b"], n)})
    pu["zip_score"] = np.where(pu.race == "b", 1.0, 0.0) + rng.normal(0, 0.3, n)
    pu["inc"] = rng.normal(0, 1, n)
    return pu


def _model(f):
    return 2 * f["zip_score"].to_numpy() + 0.5 * f["inc"].to_numpy()


def _assess(frame, **kw):
    return assess_proxy_use(
        frame, "race", {"zip_score": 0.6}, _model, ["zip_score", "inc"], n_bootstrap=100, **kw
    )


def test_proxy_use_reads_no_verdict_from_a_group_cut_to_one_row():
    pu = _proxy_use_frame()
    small = pd.concat([pu[pu.race == "a"], pu[pu.race == "b"].head(3)], ignore_index=True)
    res = _assess(small)
    assert res["status"] == "could_not_check"
    # The reason names the group and its measured rows. Its wording moved to the
    # shared small-group refusal in G2-R2 fix 01 ("... ('a': 199, 'b': 1) ...").
    assert "'b': 1)" in res["reason"]
    assert [f["state"] for f in res["features"]] == ["could_not_check"]
    # Control: the same planted proxy on groups of normal size is found.
    healthy = _assess(pu)
    assert healthy["status"] == "measured"
    assert [f["state"] for f in healthy["features"]] == ["used_by_model"]


def test_proxy_use_never_compares_an_absence_spelling_as_a_group():
    pu = _proxy_use_frame()
    rng = np.random.default_rng(1)
    spelled = pd.DataFrame(
        {"race": ["None"] * 60 + [""] * 20 + ["nan"] * 20, "zip_score": rng.normal(5, 0.3, 100)}
    ).assign(inc=rng.normal(0, 1, 100))
    res = _assess(pd.concat([pu, spelled], ignore_index=True))
    assert res["n_rows_no_readable_attribute"] == 100
    dec = res["decomposition"]
    assert {dec["group_advantaged"], dec["group_disadvantaged"]} == {"a", "b"}
    assert _assess(pu)["n_rows_no_readable_attribute"] == 0


# ---------------------------------------------------------------------------
# rank_intervals.rank_intervals


def test_rank_intervals_does_not_read_a_constant_group_as_certainty():
    rng = np.random.default_rng(11)
    rows = [("x", 0)] * 6 + [("r", 1)] * 6 + [("u", 1)] * 6 + [("v", 1)] * 6
    for _ in range(1000):
        rows += [("p", int(rng.random() < 0.4)), ("q", int(rng.random() < 0.5))]
        rows += [("s", int(rng.random() < 0.1)), ("t", int(rng.random() < 0.6))]
    df = pd.DataFrame(rows, columns=["grp", "y"])
    findings = [
        {"id": "tiny_perfect", "attribute": "grp", "outcome": "y", "group": "x", "reference": "r"},
        {"id": "tiny_zero", "attribute": "grp", "outcome": "y", "group": "u", "reference": "v"},
        {"id": "big", "attribute": "grp", "outcome": "y", "group": "p", "reference": "q"},
        {"id": "bigger", "attribute": "grp", "outcome": "y", "group": "s", "reference": "t"},
    ]
    out = rank_intervals(df, findings, n_boot=300, measure="difference")
    by_id = {f["id"]: f for f in out["findings"]}
    for fid in ("tiny_perfect", "tiny_zero"):
        assert by_id[fid]["status"] == "not_rankable"
        assert "same outcome in every row" in by_id[fid]["reason"]
        assert "rank_interval" not in by_id[fid]
    # Control: the two findings with variation are still ranked, bigger first.
    assert out["status"] == "measured"
    assert by_id["bigger"]["rank_interval"] == [1, 1] and by_id["big"]["rank_interval"] == [2, 2]


def test_rank_intervals_a_pair_with_no_spread_does_not_blur_the_others():
    # The same finding listed twice: their difference never moves (se 0). Its
    # statistic is 0, so it neither separates the pair nor inflates the
    # critical value the finding uses against the clearly different one.
    rng = np.random.default_rng(5)
    rows = []
    for _ in range(600):
        rows += [("p", int(rng.random() < 0.40)), ("q", int(rng.random() < 0.45))]
        rows += [("s", int(rng.random() < 0.10)), ("t", int(rng.random() < 0.60))]
    df = pd.DataFrame(rows, columns=["grp", "y"])
    findings = [
        {"id": "pq", "attribute": "grp", "outcome": "y", "group": "p", "reference": "q"},
        {"id": "pq_again", "attribute": "grp", "outcome": "y", "group": "p", "reference": "q"},
        {"id": "st", "attribute": "grp", "outcome": "y", "group": "s", "reference": "t"},
    ]
    out = rank_intervals(df, findings, n_boot=300, measure="difference")
    by_id = {f["id"]: f for f in out["findings"]}
    assert by_id["pq"]["indistinguishable_from"] == ["pq_again"]
    assert by_id["pq"]["rank_interval"] == [2, 3]
    assert by_id["st"]["rank_interval"] == [1, 1]
    assert np.isfinite(out["critical_values"]["pq"])


# ---------------------------------------------------------------------------
# remedy.group_findings


def _remedy_report(b_share=0.5, n=3000, biased=False, seed=3):
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < b_share, "B", "A").astype(object)
    approved = rng.random(n) < (np.where(g == "B", 0.3, 0.5) if biased else 0.5)
    df = pd.DataFrame(
        {
            "group": g,
            "x": rng.normal(0, 1, n) + (np.where(g == "B", -0.8, 0.0) if biased else 0.0),
            "approved": approved.astype(int),
        }
    )
    return BiasDetector(
        df,
        ["group"],
        label_column="approved",
        feature_columns=["x"],
        benchmarks={"group": {"A": 0.5, "B": 0.5}},
    ).full_audit()


def test_cause_count_counts_findings_not_results():
    null = group_findings(_remedy_report(), decision_column="approved")
    assert [f["kind"] for f in null["findings"]] == [None]
    assert null["cause_count"] == 0
    # 20 rows in all, under min_group_size: representation is insufficient_data.
    rng = np.random.default_rng(0)
    tiny = pd.DataFrame(
        {
            "group": ["A"] * 15 + ["B"] * 5,
            "x": rng.normal(size=20),
            "approved": rng.integers(0, 2, 20),
        }
    )
    rep = BiasDetector(
        tiny,
        ["group"],
        label_column="approved",
        feature_columns=["x"],
        benchmarks={"group": {"A": 0.5, "B": 0.5}},
    ).full_audit()
    insufficient = group_findings(rep, decision_column="approved")
    assert [str(getattr(r.severity, "value", r.severity)) for r in rep.representation_findings] == [
        "insufficient_data"
    ]
    assert all(f["kind"] is None for f in insufficient["findings"])
    assert insufficient["cause_count"] == 0
    # Control: a planted shortfall with its disparity children is one cause, and
    # every other finding one more.
    biased = group_findings(_remedy_report(b_share=0.08, biased=True), decision_column="approved")
    kinds = [f["kind"] for f in biased["findings"]]
    assert None not in kinds and "representation_under" in kinds
    children = sum(len(g["children"]) for g in biased["groups"])
    assert biased["cause_count"] == len(kinds) - children


# ---------------------------------------------------------------------------
# representation.calculate_representation_ratio


@pytest.mark.parametrize("spelling", ["None", "", "nan", " NULL "])
def test_representation_ratio_discloses_absence_spellings_as_its_sibling_does(spelling):
    df = pd.DataFrame({"sex": ["m"] * 130 + ["f"] * 110 + [spelling] * 60})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = calculate_representation_ratio(df, "sex", "f", 0.5)
    assert res["n_absence_spellings"] == 60 and res["n_unknown"] == 60
    assert res["absence_spellings"] == [spelling]
    assert any("SPELLING OF ABSENCE" in str(w.message) for w in caught)
    # Kept as the sibling keeps them, so the share is over all 300 rows.
    assert res["representation_ratio"] == pytest.approx((110 / 300) / 0.5)


def test_representation_ratio_control_real_missing_values_are_dropped_silently():
    df = pd.DataFrame({"sex": ["m"] * 130 + ["f"] * 110 + [None] * 60})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = calculate_representation_ratio(df, "sex", "f", 0.5)
    assert res["n_absence_spellings"] == 0 and res["n_unknown"] == 60
    assert res["representation_ratio"] == pytest.approx((110 / 240) / 0.5)
    assert res["is_underrepresented"] is False
    assert not any("SPELLING OF ABSENCE" in str(w.message) for w in caught)


# ---------------------------------------------------------------------------
# selection.selection_diagnostics


def _selection_frame(seed=23, n=4000):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n)
    f = rng.normal(0, 1, n)
    y_true = (rng.random(n) < 1 / (1 + np.exp(-f))).astype(int)
    p_sel = 1 / (1 + np.exp(-(1.5 * f + np.where(g == "B", -1.0, 0.5))))
    sel = (rng.random(n) < p_sel).astype(int)
    return pd.DataFrame({"g": g, "f": f, "sel": sel, "y": np.where(sel == 1, y_true, np.nan)})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"smd_threshold": NAN},
        {"smd_threshold": 0},
        {"smd_threshold": -0.1},
        {"smd_threshold": float("inf")},
        {"smd_threshold": "0.1"},
        {"ipw_clip": NAN},
        {"ipw_clip": 0},
        {"ipw_clip": 1},
        {"ipw_clip": 2},
    ],
    ids=lambda kw: f"{next(iter(kw))}={next(iter(kw.values()))}",
)
def test_selection_refuses_a_threshold_or_clip_out_of_range(kwargs):
    with pytest.raises(ConfigurationError, match=next(iter(kwargs))):
        selection_diagnostics(
            _selection_frame(),
            protected_attributes=["g"],
            selected="sel",
            outcome="y",
            n_bootstrap=0,
            **kwargs,
        )


def test_selection_control_reads_the_planted_imbalance():
    df = _selection_frame()
    res = selection_diagnostics(
        df, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=0
    )
    for grp, block in res["attributes"]["g"]["groups"].items():
        m = df.g == grp
        on, off = df.f[m & (df.sel == 1)], df.f[m & (df.sel == 0)]
        smd = (on.mean() - off.mean()) / np.sqrt((on.var() + off.var()) / 2)
        bal = {b["feature"]: b for b in block["feature_balance"]}["f"]
        assert bal["smd"] == pytest.approx(smd, abs=0.05) and bal["imbalanced"] is True


# ---------------------------------------------------------------------------
# statistical.detect_temporal_drift


def _drift_frame(seed=3, n=800):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {"g": rng.choice(["A", "B"], n), "when": np.repeat(["2024-01-01", "2024-06-01"], n // 2)}
    )
    p = np.where((df.g == "B") & (df.when == "2024-06-01"), 0.2, 0.5)
    df["y"] = (rng.random(n) < p).astype(int)
    return df


@pytest.mark.parametrize(
    "coding",
    [{1: 2, 0: 1}, {1: 1, 0: 2}, {1: 1, 0: -1}, {1: -1, 0: 1}, "constant"],
    ids=["2fav", "1fav-of-1-2", "-1/1", "1/-1", "constant-0.7"],
)
def test_drift_takes_no_selection_rate_from_a_code_that_is_not_zero_one(coding):
    df = _drift_frame()
    coded = df.assign(y=0.7) if coding == "constant" else df.assign(y=df.y.map(coding))
    res = detect_temporal_drift(coded, ["g"], time_column="when", prediction="y")
    assert res["available"] is True
    entry = res["drift"][0]
    assert entry["selectionRateStatus"] == "could_not_measure"
    assert entry["selectionRateFirst"] is None and entry["selectionRateShift"] is None
    assert "Recode it to 0/1" in entry["selectionRateNotMeasuredReason"]
    assert res["predictionNotReadReason"] == entry["selectionRateNotMeasuredReason"]
    assert "NOT assessed" in res["summary"]
    assert res["nRowsWithUnreadablePrediction"] == len(df)


def test_drift_control_zero_one_decisions_and_scores_are_read():
    df = _drift_frame()
    res = detect_temporal_drift(df, ["g"], time_column="when", prediction="y")
    entry = res["drift"][0]
    assert res["severity"] == "warn" and entry["driftedGroups"] == ["B"]
    late_b = df[(df.g == "B") & (df.when == "2024-06-01")].y.mean()
    early_b = df[(df.g == "B") & (df.when == "2024-01-01")].y.mean()
    b_row = {r["group"]: r for r in entry["groupSelection"]}["B"]
    assert b_row["shift"] == pytest.approx(late_b - early_b, abs=1e-3)
    assert res["predictionNotReadReason"] is None
    rng = np.random.default_rng(0)
    scores = df.assign(y=df.y * 0.5 + rng.random(len(df)) * 0.4)
    assert (
        detect_temporal_drift(scores, ["g"], time_column="when", prediction="y")["drift"][0][
            "selectionRateStatus"
        ]
        == "measured"
    )


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"alpha": NAN}, "alpha"),
        ({"alpha": 0}, "alpha"),
        ({"material_shift": NAN}, "material_shift"),
        ({"material_shift": -1}, "material_shift"),
    ],
)
def test_drift_reports_a_setting_that_is_not_one_as_unavailable(kwargs, name):
    res = detect_temporal_drift(_drift_frame(), ["g"], time_column="when", prediction="y", **kwargs)
    # Refused by this screen at its boundary, naming itself, not by whichever
    # layer happens to trip over the value first.
    assert res["available"] is False
    assert f"detect_temporal_drift: {name}" in res["reason"]


# ---------------------------------------------------------------------------
# statistical.missing_demographic_bounds


def _bounds_frame(groups, unknown):
    rows = []
    for g, (x, n) in groups.items():
        rows += [(g, 1)] * x + [(g, 0)] * (n - x)
    x_u, n_u = unknown
    rows += [(None, 1)] * x_u + [(None, 0)] * (n_u - x_u)
    return pd.DataFrame(rows, columns=["g", "y"])


def test_bounds_over_a_reference_that_selected_nobody_change_the_reading():
    out = missing_demographic_bounds(
        _bounds_frame({"A": (0, 100), "B": (0, 100)}, (10, 20)), "y", "g"
    )
    b = out["groups"]["B"]
    assert b["impact_ratio_bounds"][0] == pytest.approx(0.0)
    assert b["impact_ratio_bounds"][1] is None and b["impact_ratio_upper_unbounded"] is True
    assert b["four_fifths_reading_changes"] is True
    assert out["four_fifths_reading_changes"] is True


def test_bounds_that_are_zero_over_zero_are_not_read_as_unchanged():
    out = missing_demographic_bounds(
        _bounds_frame({"A": (0, 100), "B": (0, 100), "C": (50, 100)}, (0, 20)),
        "y",
        "g",
        reference="A",
    )
    assert out["groups"]["B"]["four_fifths_reading_changes"] is None
    assert "0 over 0" in out["groups"]["B"]["four_fifths_reading_reason"]
    assert out["groups"]["C"]["four_fifths_reading_changes"] is False
    assert out["four_fifths_reading_changes"] is None


@pytest.mark.parametrize("threshold", [NAN, 0, -0.8, float("inf"), "0.8"])
def test_bounds_refuse_a_threshold_that_is_not_one(threshold):
    with pytest.raises(ConfigurationError, match="threshold"):
        missing_demographic_bounds(
            _bounds_frame({"A": (60, 100), "B": (45, 100)}, (15, 20)), "y", "g", threshold=threshold
        )


def test_bounds_control_recomputed():
    out = missing_demographic_bounds(
        _bounds_frame({"A": (60, 100), "B": (45, 100)}, (15, 20)), "y", "g"
    )
    worst = (45 / 105) / (75 / 115)
    best = (60 / 115) / (60 / 105)
    assert out["groups"]["B"]["impact_ratio_bounds"] == pytest.approx((worst, best))
    assert out["groups"]["B"]["impact_ratio_upper_unbounded"] is False
    assert out["four_fifths_reading_changes"] is True


def test_pulse_ll144_bounds_carry_the_reading_the_library_returns():
    frame = _bounds_frame({"A": (0, 100), "B": (0, 100)}, (10, 20))
    res = _ll144_bounds(frame["g"], frame["y"].to_numpy())
    assert res["summary"]["fourFifthsReadingChanges"] is True
    assert res["rows"]["B"]["impactRatioUpperUnbounded"] is True
    healthy = _bounds_frame({"A": (60, 100), "B": (60, 100)}, (1, 20))
    calm = _ll144_bounds(healthy["g"], healthy["y"].to_numpy())
    assert calm["summary"]["fourFifthsReadingChanges"] is False


# ---------------------------------------------------------------------------
# subgroups.SubgroupFinding: the third state of its p-values and its stage


def test_a_subgroup_finding_built_without_a_test_carries_no_p_value():
    sf = SG.SubgroupFinding(
        rule="r",
        predicates=[],
        depth=1,
        role="discovered",
        stage="discovered",
        rate_kind="selection",
        n=40,
        n_rest=60,
        events=10,
        events_rest=30,
        rate=0.25,
        rate_rest=0.5,
    )
    assert sf.pvalue is None and sf.adjusted_pvalue is None
    assert sf.to_dict()["pvalue"] is None
    scan = SG.scan_subgroups(
        _cell_frame(), "y", protected_attributes=["sex", "eth"], confirmation="none"
    )
    assert scan["subgroups"]
    for rec in scan["subgroups"]:
        assert rec["stage"] == "discovered"
        assert rec["pvalue"] is None and rec["adjusted_pvalue"] is None


def test_a_rule_with_no_comparison_is_never_confirmed(monkeypatch):
    d = _cell_frame()
    control = SG.scan_subgroups(d, "y", protected_attributes=["sex", "eth"])
    assert _confirmed(control), "the control must confirm the planted cell"
    # A held-out comparison whose adjusted p-value is not a number made no
    # comparison: the rule stays not_confirmed, with no adjusted p-value.
    monkeypatch.setattr(SG, "_by_adjust", lambda p, a: np.full(len(p), np.nan))
    res = SG.scan_subgroups(
        d, "y", protected_attributes=["sex", "eth"], declared=[{"sex": "F", "eth": "Y"}]
    )
    roles = {s["role"] for s in res["subgroups"]}
    assert roles == {"declared", "discovered"} and _confirmed(res) == []
    assert all(s["adjusted_pvalue"] is None for s in res["subgroups"])


# ---------------------------------------------------------------------------
# Pulse: a native historical finding names every class its column carries


def test_pulse_native_historical_finding_does_not_pick_one_of_two_classes():
    from vfairness.operations.pulse.orchestrator import run_pulse

    rng = np.random.default_rng(0)
    n = 1500
    race = rng.choice(["a", "b"], n)
    zips = np.where(
        race == "a",
        rng.choice(["10001", "10002", "10003"], n),
        rng.choice(["20001", "20002", "20003"], n),
    )
    df = pd.DataFrame({"race": race, "race_zip_code": zips, "zip_code": rng.permutation(zips)})
    df["decision"] = (rng.random(n) < np.where(race == "a", 0.6, 0.4)).astype(int)
    res = run_pulse(
        df, {"protected_attributes": ["race"], "decision_column": "decision", "domain": "lending"}
    )
    pats = {
        b["attribute"]: b["historicalPattern"]
        for b in res["data"]["bias"]
        if b.get("type") == "historical" and b.get("historicalPattern")
    }
    # 'race_zip_code' is race AND geography: attribute_historical_pattern
    # refuses to pick, and the native finding no longer picks either.
    assert pats["race_zip_code"]["attribute_class"] is None
    assert sorted(pats["race_zip_code"]["attribute_classes_matched"]) == ["geographic", "race"]
    # Control: a column with one class still names it.
    assert pats["zip_code"]["attribute_class"] == "geographic"
    assert pats["zip_code"]["attribute_classes_matched"] == ["geographic"]
