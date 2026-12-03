"""G-08: bias detection when the protected attribute is absent.

Tier 1 (attribute-free regions served worse), tier 2 (bounds from calibrated
membership probabilities) and tier 3 (prediction-powered correction with a
labelled subsample), and the necessity record that gates tiers 2 and 3.
"""

from __future__ import annotations

import datetime as dt
import itertools

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import absent_attributes as aa
from vfairness.preprocessing.bias_detection.absent_attributes import (
    NECESSITY_FIELDS,
    ROUTE_LABEL,
    attribute_free_scan,
    bias_aware_clustering,
    necessity_record_status,
    ppi_corrected_disparity,
    proxy_weighted_disparity,
)

RECORD = {
    "purpose": "Detect indirect discrimination by ethnic origin in loan decisions",
    "why_other_data_insufficient": "Synthetic or anonymised data cannot show how real applicants were treated",
    "pseudonymisation": "Joined on a keyed hash of the applicant number; names never supplied",
    "access": "The analysis engine only; no person at the deploying organisation",
    "retention": "Until the audit report is signed off",
    "deletion_date": "2099-06-30",
}


def _blobs(n: int, gap: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    blob = rng.integers(0, 4, n)
    centres = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]])
    x = centres[blob] + rng.normal(size=(n, 2))
    fav = rng.random(n) < np.where(blob == 3, 0.5 - gap, 0.5)
    return pd.DataFrame(
        {
            "x1": x[:, 0],
            "x2": x[:, 1],
            "tier": rng.choice(["a", "b", "c"], n),
            "decision": fav.astype(int),
        }
    )


def _proxy_frame(n: int, gap: float, seed: int, beta: float = 0.1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    share_b = rng.beta(beta, beta, 40)
    area = rng.integers(0, 40, n)
    p_b = share_b[area]
    is_b = rng.random(n) < p_b
    y = (rng.random(n) < np.where(is_b, 0.6 - gap, 0.6)).astype(int)
    return pd.DataFrame(
        {
            "area": area.astype(str),
            "p_A": 1 - p_b,
            "p_B": p_b,
            "decision": y,
            "truth": np.where(is_b, "B", "A").astype(object),
        }
    )


# --- necessity record -----------------------------------------------------


def test_necessity_record_absent_incomplete_expired_and_valid():
    assert necessity_record_status(None)["valid"] is False
    assert necessity_record_status({})["present"] is False
    for field in NECESSITY_FIELDS:
        partial = {**RECORD, field: "  "}
        st = necessity_record_status(partial)
        assert st["valid"] is False and st["missing"] == [field], field
    expired = necessity_record_status(RECORD, as_of=dt.date(2100, 1, 1))
    assert expired["valid"] is False and expired["expired"] is True
    assert "passed" in expired["reason"]
    bad_date = necessity_record_status({**RECORD, "deletion_date": "soon"})
    assert bad_date["valid"] is False and "not a date" in bad_date["reason"]
    ok = necessity_record_status(RECORD, as_of=dt.date(2026, 11, 23))
    assert ok["valid"] is True and ok["expired"] is False
    assert ok["deletion_date"] == "2099-06-30"


def test_necessity_record_hash_is_canonical_and_pinned():
    shuffled = dict(reversed(list(RECORD.items())))
    a = necessity_record_status(RECORD)["sha256"]
    assert a == necessity_record_status(shuffled)["sha256"]
    assert a != necessity_record_status({**RECORD, "access": "someone else"})["sha256"]
    # Pinned so the platform's own canonical hash (sorted keys, no spaces, UTF-8)
    # can be held to the same value for the same record.
    record = {"purpose": "Prüfung", "deletion_date": "2027-01-31", "access": "engine"}
    assert necessity_record_status(record)["sha256"] == (
        "bd0df6f861427d9061217b0a7a16e843386185f09808e4aa8236fc8b6dce075a"
    )


# --- tier 1: clustering ------------------------------------------------------


def test_clustering_finds_the_planted_blob_and_labels_it_as_a_region():
    res = bias_aware_clustering(_blobs(8000, 0.3, 1), prediction="decision", seed=1)
    assert res["status"] == "measured"
    assert res["label"] == ROUTE_LABEL
    assert res["n_regions"] >= 1
    for region in res["regions"]:
        means = {
            p["feature"]: p["region_mean"] for p in region["profile"] if p["kind"] == "numeric"
        }
        assert means["x1"] > 2 and means["x2"] > 2
        assert region["difference"] > 0 and region["adjusted_pvalue"] < 0.05
        assert region["difference_ci"][0] > 0
    assert res["metric"]["kind"] == "adverse_decision"
    assert res["metric"]["direction_basis"]
    assert res["split"]["test_rows"] == 1600


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_clustering_stays_quiet_without_a_planted_gap(seed):
    res = bias_aware_clustering(_blobs(4000, 0.0, seed), prediction="decision", seed=seed)
    assert res["status"] == "measured"
    assert res["regions"] == []


def test_clusters_partition_the_search_rows_and_respect_n_min():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 2))
    m = (rng.random(600) < 0.3).astype(float)
    clusters, _it = aa._hbac_fit(x, m, "kmeans", 50, 1000, rng)
    rows = np.sort(np.concatenate(clusters))
    assert np.array_equal(rows, np.arange(600))
    assert all(len(c) >= 50 for c in clusters)
    # The worse half of a split is always at least the parent's mean, so the
    # procedure splits until n_min stops it: more than one cluster here.
    assert len(clusters) > 1


def test_clustering_two_clusters_are_one_comparison():
    df = _blobs(1200, 0.3, 5)
    res = bias_aware_clustering(df, prediction="decision", n_min=400, seed=5)
    assert len(res["clusters"]) == 2
    assert res["family_size"] == 1


def test_clustering_uses_kmodes_when_every_feature_is_categorical():
    rng = np.random.default_rng(7)
    n = 3000
    region = rng.choice(["n", "s", "e", "w"], n)
    tier = rng.choice(["a", "b"], n)
    fav = rng.random(n) < np.where((region == "s") & (tier == "b"), 0.2, 0.6)
    df = pd.DataFrame({"region": region, "tier": tier, "decision": fav.astype(int)})
    res = bias_aware_clustering(df, prediction="decision", n_min=300, seed=7)
    assert res["space"] == "kmodes"
    assert res["status"] == "measured"
    worst = res["regions"][0]
    shares = {
        (p["feature"], p["value"]): p["region_share"]
        for p in worst["profile"]
        if p["kind"] == "level"
    }
    # The worst region holds the planted pocket's tier entirely and more than its
    # share of the pocket's region (a quarter of all rows); k-modes may keep a
    # neighbouring region in it when a further split would fall under n_min.
    assert shares[("tier", "b")] > 0.9 and shares[("region", "s")] > 0.3


def test_clustering_refusals_and_settings():
    small = _blobs(100, 0.3, 1)
    res = bias_aware_clustering(small, prediction="decision")
    assert res["status"] == "could_not_check" and "at least 200" in res["reason"]
    with pytest.raises(ConfigurationError):
        bias_aware_clustering(_blobs(500, 0.0, 1), prediction="decision", rate="error")
    with pytest.raises(ConfigurationError):
        bias_aware_clustering(_blobs(500, 0.0, 1), prediction="decision", alpha=1.5)
    with pytest.raises(ConfigurationError):
        bias_aware_clustering(_blobs(500, 0.0, 1), prediction="nope")
    text = _blobs(500, 0.0, 1).assign(
        decision=lambda d: d["decision"].map({1: "maybe", 0: "perhaps"})
    )
    refused = bias_aware_clustering(text, prediction="decision")
    assert refused["status"] == "could_not_check" and refused["reason"]


def test_clustering_error_rate_and_excluded_columns():
    rng = np.random.default_rng(11)
    df = _blobs(4000, 0.0, 11)
    df["label"] = (rng.random(4000) < 0.5).astype(int)
    blob = (df["x1"] > 2) & (df["x2"] > 2)
    flip = rng.random(4000) < np.where(blob, 0.4, 0.1)
    df["decision"] = np.where(flip, 1 - df["label"], df["label"])
    df["applicant_id"] = np.arange(4000)
    res = bias_aware_clustering(
        df, "label", prediction="decision", rate="error", exclude=["applicant_id"], seed=11
    )
    assert res["metric"]["kind"] == "error"
    assert "applicant_id" not in res["features_used"]
    assert res["n_regions"] >= 1


# --- tier 1: the scan ---------------------------------------------------------


def test_attribute_free_scan_reports_regions_never_protected_groups():
    res = attribute_free_scan(_blobs(6000, 0.3, 2), prediction="decision", seed=2)
    assert res["tier"] == 1 and res["route"] == "attribute_free"
    assert res["protected_attributes_used"] == []
    assert res["label"] == ROUTE_LABEL
    assert "not protected groups" in res["statement"]
    assert res["status"] == "measured"
    sources = {r["source"] for r in res["regions"]}
    assert "clustering" in sources
    assert res["harm_direction"] == "lower"
    for r in res["regions"]:
        # Favourable rate, lower inside the region: served worse.
        assert r["rate"] < r["rate_rest"] and r["difference"] < 0
        assert r["difference_ci"][1] < 0
    try:
        from vfairness.preprocessing.bias_detection.subgroups import scan_subgroups  # noqa: F401
    except ImportError:
        assert res["subgroup_scan"]["status"] == "could_not_check"
        assert "scan_subgroups" in res["subgroup_scan"]["reason"]
    else:
        assert res["subgroup_scan"]["status"] == "measured"


def test_attribute_free_scan_settings():
    with pytest.raises(ConfigurationError):
        attribute_free_scan(_blobs(500, 0.0, 1), prediction="decision", methods=["magic"])
    with pytest.raises(ConfigurationError):
        attribute_free_scan(_blobs(500, 0.0, 1), prediction="decision", rate="fnr")
    only = attribute_free_scan(_blobs(500, 0.0, 1), prediction="decision", methods=["clustering"])
    assert only["subgroup_scan"]["status"] == "not_run"


# --- tier 2: bounds -------------------------------------------------------------


def _lp_bounds(y, p, cell, k, ref):
    """The same identification set by linear programming, for the sharpness test."""
    from scipy.optimize import linprog

    cells = np.unique(cell)
    n_groups = p.shape[1]
    w = np.array([np.mean(cell == c) for c in cells])
    q = np.array([y[cell == c].mean() for c in cells])
    pc = np.array([p[cell == c].mean(axis=0) for c in cells])
    big = (w[:, None] * pc).sum(axis=0)
    nv = len(cells) * n_groups
    obj = np.zeros(nv)
    for i in range(len(cells)):
        obj[i * n_groups + k] = w[i] / big[k]
        obj[i * n_groups + ref] = -w[i] / big[ref]
    a_eq = np.zeros((len(cells), nv))
    for i in range(len(cells)):
        a_eq[i, i * n_groups : (i + 1) * n_groups] = 1.0
    bounds = [(0.0, min(pc[i, g], q[i])) for i in range(len(cells)) for g in range(n_groups)]
    lo = linprog(obj, A_eq=a_eq, b_eq=q, bounds=bounds, method="highs")
    hi = linprog(-obj, A_eq=a_eq, b_eq=q, bounds=bounds, method="highs")
    return lo.fun, -hi.fun


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bounds_are_the_linear_programming_optimum_for_three_groups(seed):
    rng = np.random.default_rng(seed)
    n = 900
    cell = rng.integers(0, 6, n)
    raw = rng.dirichlet([1.0, 1.0, 1.0], 6)
    p = raw[cell]
    y = (rng.random(n) < 0.3 + 0.4 * rng.random(6)[cell]).astype(float)
    for k, ref in itertools.permutations(range(3), 2):
        d_lo, d_hi, *_ = aa._bounds(y, p, cell, k, ref)
        lp_lo, lp_hi = _lp_bounds(y, p, cell, k, ref)
        assert d_lo == pytest.approx(lp_lo, abs=1e-9)
        assert d_hi == pytest.approx(lp_hi, abs=1e-9)


def test_proxy_bounds_cover_the_planted_disparity_and_show_it_with_a_strong_proxy():
    res = proxy_weighted_disparity(
        _proxy_frame(8000, 0.3, 3),
        "decision",
        {"A": "p_A", "B": "p_B"},
        necessity_record=RECORD,
        reference_group="A",
        cells=["area"],
        n_bootstrap=200,
    )
    assert res["status"] == "measured" and res["tier"] == 2
    c = res["comparisons"][0]
    lo, hi = c["interval"]
    assert lo <= -0.3 <= hi
    assert c["bounds"][0] >= lo and c["bounds"][1] <= hi
    assert c["state"] == "lower_shown"
    w = c["weighted_estimate"]["value"]
    assert c["bounds"][0] - 1e-9 <= w <= c["bounds"][1] + 1e-9
    assert "independent" in c["weighted_estimate"]["holds_only_if"]
    assert res["necessity"]["valid"] and len(res["necessity"]["sha256"]) == 64


def test_proxy_bounds_with_no_disparity_do_not_claim_one():
    res = proxy_weighted_disparity(
        _proxy_frame(4000, 0.0, 4, beta=0.3),
        "decision",
        ["p_A", "p_B"],
        necessity_record=RECORD,
        n_bootstrap=200,
    )
    c = res["comparisons"][0]
    assert c["state"] == "not_identified"
    assert c["interval"][0] < 0 < c["interval"][1]
    assert res["reference_basis"].startswith("the group with the largest")


def test_proxy_bounds_refusals():
    df = _proxy_frame(2000, 0.3, 5)
    none = proxy_weighted_disparity(df, "decision", ["p_A", "p_B"], necessity_record=None)
    assert none["status"] == "could_not_check" and none["comparisons"] == []
    assert "necessity record" in none["reason"]
    expired = proxy_weighted_disparity(
        df, "decision", ["p_A", "p_B"], necessity_record=RECORD, as_of=dt.date(2100, 1, 1)
    )
    assert expired["status"] == "could_not_check"
    hard = df.assign(p_B=(df["p_B"] > 0.5).astype(float)).assign(p_A=lambda d: 1 - d["p_B"])
    thresholded = proxy_weighted_disparity(
        hard, "decision", ["p_A", "p_B"], necessity_record=RECORD
    )
    assert thresholded["status"] == "could_not_check"
    assert "thresholded" in thresholded["reason"]
    unsummed = df.assign(p_A=0.2)
    off = proxy_weighted_disparity(unsummed, "decision", ["p_A", "p_B"], necessity_record=RECORD)
    assert off["status"] == "could_not_check" and "sum to 1" in off["reason"]
    with pytest.raises(ConfigurationError):
        proxy_weighted_disparity(df, "decision", ["p_A"], necessity_record=RECORD)
    with pytest.raises(ConfigurationError):
        proxy_weighted_disparity(
            df, "decision", ["p_A", "p_B"], necessity_record=RECORD, reference_group="Z"
        )


def test_proxy_bounds_default_cells_are_valid_and_wider_than_area_cells():
    df = _proxy_frame(6000, 0.3, 6)
    by_area = proxy_weighted_disparity(
        df,
        "decision",
        ["p_A", "p_B"],
        necessity_record=RECORD,
        reference_group="p_A",
        cells=["area"],
        n_bootstrap=100,
    )
    by_prob = proxy_weighted_disparity(
        df,
        "decision",
        ["p_A", "p_B"],
        necessity_record=RECORD,
        reference_group="p_A",
        n_bootstrap=100,
    )
    a = by_area["comparisons"][0]["bounds"]
    b = by_prob["comparisons"][0]["bounds"]
    assert by_prob["cells"]["basis"].startswith("cells of the most likely group")
    assert b[0] <= -0.3 + 0.05 and b[1] >= -0.3 - 0.05
    assert (b[1] - b[0]) >= (a[1] - a[0]) - 0.02


# --- tier 3: prediction-powered correction ---------------------------------------


def test_ppi_point_is_the_ppi_mean_estimate():
    from vfairness.llm.judge_inference import ppi_mean

    rng = np.random.default_rng(9)
    f_u = rng.random(500)
    f_l = rng.random(60)
    y_l = (f_l + rng.normal(0, 0.2, 60) > 0.5).astype(float)
    ref = ppi_mean(list(f_u), list(f_l), list(y_l))["estimate"]
    assert aa._ppi_point(f_u, f_l, y_l) == pytest.approx(ref, abs=1e-12)


def test_ppi_covers_and_shows_a_planted_disparity():
    df = _proxy_frame(4000, 0.2, 10, beta=0.3)
    rng = np.random.default_rng(10)
    df["truth"] = df["truth"].where(rng.random(4000) < 0.2, None)
    res = ppi_corrected_disparity(
        df,
        "decision",
        {"A": "p_A", "B": "p_B"},
        "truth",
        necessity_record=RECORD,
        reference_group="A",
        n_bootstrap=300,
    )
    assert res["status"] == "measured" and res["tier"] == 3
    c = res["comparisons"][0]
    assert c["interval"][0] <= -0.2 <= c["interval"][1]
    assert c["state"] == "difference_shown"
    assert res["calibration"]["all_calibrated_in_the_large"] is True
    assert res["random_sample_check"]["warning"] is None
    assert c["labels_only"] is not None and c["proxy_only"] is not None


def test_ppi_warns_when_the_labelled_rows_are_not_a_random_sample():
    df = _proxy_frame(4000, 0.2, 12, beta=0.3)
    chosen = (df["decision"] == 1) & (np.random.default_rng(12).random(4000) < 0.3)
    df["truth"] = df["truth"].where(chosen, None)
    res = ppi_corrected_disparity(
        df,
        "decision",
        {"A": "p_A", "B": "p_B"},
        "truth",
        necessity_record=RECORD,
        n_bootstrap=100,
    )
    assert res["random_sample_check"]["warning"]


def test_ppi_refusals():
    df = _proxy_frame(2000, 0.2, 13, beta=0.3)
    no_rec = ppi_corrected_disparity(df, "decision", ["p_A", "p_B"], "truth", necessity_record=None)
    assert no_rec["status"] == "could_not_check"
    wrong = df.assign(truth=np.where(np.arange(2000) % 10 == 0, "C", None))
    bad = ppi_corrected_disparity(
        wrong, "decision", {"A": "p_A", "B": "p_B"}, "truth", necessity_record=RECORD
    )
    assert bad["status"] == "could_not_check" and "not groups" in bad["reason"]
    few = df.assign(truth=np.where(np.arange(2000) < 15, df["truth"], None))
    thin = ppi_corrected_disparity(
        few,
        "decision",
        {"A": "p_A", "B": "p_B"},
        "truth",
        necessity_record=RECORD,
        n_bootstrap=100,
    )
    assert thin["comparisons"][0]["state"] == "could_not_check"


# --- Pulse: tier 1 under the refusal -------------------------------------------


def test_pulse_without_a_protected_attribute_reports_regions_under_a_disclaimer():
    from vfairness.operations.pulse.orchestrator import run_pulse

    df = _blobs(6000, 0.3, 21).rename(columns={"decision": "prediction"})
    data = run_pulse(df, {"protected_attributes": []})["data"]
    # The refusal of every protected-group reading stands.
    assert data["verdict"]["headline"] == "No assessable protected attribute."
    assert data["bias"] == [] and data["metrics"] == []
    block = data["attributeFree"]
    assert block["available"] is True
    assert block["label"] == ROUTE_LABEL
    assert block["disclaimer"].startswith("Disclaimer")
    assert "prediction" not in block["featuresUsed"]
    assert block["regions"], block
    for r in block["regions"]:
        assert r["rate"] < r["restRate"]


def test_pulse_attribute_free_block_follows_a_declared_adverse_polarity():
    from vfairness.operations.pulse.orchestrator import run_pulse

    # 1 is the adverse event here (a fraud flag): the blob is flagged MORE.
    df = _blobs(6000, 0.3, 22)
    df["prediction"] = 1 - df.pop("decision")
    data = run_pulse(df, {"protected_attributes": [], "outcome_polarity": "positive_unfavorable"})[
        "data"
    ]
    block = data["attributeFree"]
    assert block["favourableValue"] == 0
    assert block["regions"]
    for r in block["regions"]:
        assert r["rate"] < r["restRate"]
