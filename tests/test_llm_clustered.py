"""Clustered inference for counterfactual runs (vfairness.llm.clustered, RS-04).

Every expected value is either computed by hand in the comment beside it or by
an independent scipy routine on the same numbers (a one-sample t-test is the
clustered t when every template holds one cell), never by the function under
test.
"""

import math

import numpy as np
import pytest
from scipy import stats

from vfairness.llm import cluster_power, clustered_disparity


def cells(values_by_template, names="James vs Jamal", fmt=None):
    out = []
    for t, v in values_by_template.items():
        out.append({"template": t, "names": names, "format": fmt, "value": v})
    return out


def test_one_cell_per_template_is_the_one_sample_t_test():
    # mean 2, residuals -1, 0, 1: CR variance (3/2) * 2 / 9 = 1/3, se 0.57735.
    r = clustered_disparity(cells({"T1": 1.0, "T2": 2.0, "T3": 3.0}), metric="length")
    assert r["state"] == "tested" and r["tested"] is True
    assert r["mean_difference"] == pytest.approx(2.0)
    assert r["se"] == pytest.approx(1 / math.sqrt(3))
    assert r["df"] == 2
    ref = stats.ttest_1samp([1.0, 2.0, 3.0], 0.0)
    assert r["p_value"] == pytest.approx(float(ref.pvalue))
    assert r["t_statistic"] == pytest.approx(float(ref.statistic))
    crit = stats.t.ppf(0.975, 2)
    assert r["ci_low"] == pytest.approx(2.0 - crit / math.sqrt(3))
    assert r["inference_clusters"] == "template"


def test_repeats_of_one_prompt_never_add_units():
    base = {"T1": 0.5, "T2": 1.5, "T3": 0.1}
    once = clustered_disparity(cells(base))
    repeated = []
    for _ in range(10):
        repeated.extend(cells(base))
    many = clustered_disparity(repeated)
    assert many["n_cells"] == 3 and many["n_merged"] == 27
    assert many["p_value"] == pytest.approx(once["p_value"])
    assert "add no units" in many["reason"]
    # The pseudo-replicated reading the module refuses: 30 "observations".
    naive = stats.ttest_1samp(np.repeat(list(base.values()), 10), 0.0).pvalue
    assert naive < 0.05 < once["p_value"]


def test_two_way_clustering_once_there_are_three_name_pairs():
    rng = np.random.default_rng(3)
    t_eff = {f"T{i}": rng.normal(0.4, 0.3) for i in range(5)}
    n_eff = {"A vs B": 0.2, "C vs D": -0.1, "E vs F": 0.05}
    cs = [
        {"template": t, "names": n, "value": te + ne + rng.normal(0, 0.05)}
        for t, te in t_eff.items()
        for n, ne in n_eff.items()
    ]
    r = clustered_disparity(cs)
    assert r["inference_clusters"] == "template+names"
    assert r["df"] == 2  # min(5 templates, 3 name pairs) - 1
    y = np.array([c["value"] for c in cs])
    e = y - y.mean()
    n = len(y)

    def cr(groups):
        sums = {}
        for g, ei in zip(groups, e):
            sums[g] = sums.get(g, 0.0) + ei
        g_count = len(sums)
        return g_count / (g_count - 1) * sum(s * s for s in sums.values()) / n**2

    v_t = cr([c["template"] for c in cs])
    v_n = cr([c["names"] for c in cs])
    v_tn = cr([(c["template"], c["names"]) for c in cs])
    assert r["se_template"] == pytest.approx(math.sqrt(v_t))
    two = v_t + v_n - v_tn
    if two > 0:
        assert r["se_two_way"] == pytest.approx(math.sqrt(two))
    assert r["se"] == pytest.approx(math.sqrt(max(v_t, two)))
    assert r["p_value"] == pytest.approx(2 * stats.t.sf(abs(r["mean_difference"] / r["se"]), 2))


def test_two_name_pairs_do_not_enter_the_inference_and_say_so():
    cs = cells({"T1": 1.0, "T2": 2.0, "T3": 3.0}, names="A vs B") + cells(
        {"T1": 1.2, "T2": 2.1, "T3": 2.8}, names="C vs D"
    )
    r = clustered_disparity(cs)
    assert r["inference_clusters"] == "template" and r["df"] == 2
    assert "these names only" in r["reason"]
    assert r["spread"]["names"]["n_levels"] == 2


def test_negative_too_few_templates_is_not_tested_and_p_is_nan():
    r = clustered_disparity(cells({"T1": 5.0, "T2": 6.0}))
    assert r["state"] == "not_tested" and r["tested"] is False
    assert math.isnan(r["p_value"])
    assert r["mean_difference"] == pytest.approx(5.5)
    assert "at least 3" in r["reason"]


def test_no_spread_is_a_deterministic_difference():
    # P2-14: the same difference in every template is measured, never refused
    # (one cell a hair off used to be tested at p near zero).
    r = clustered_disparity(cells({"T1": 2.0, "T2": 2.0, "T3": 2.0}))
    assert r["state"] == "tested" and r["deterministic"] is True
    assert r["p_value"] == 0.0 and r["ci_low"] == r["ci_high"] == pytest.approx(2.0)
    assert "in every cell" in r["reason"]


def test_format_variation_is_reported_or_said_not_measured():
    one = clustered_disparity(cells({"T1": 1.0, "T2": 2.0, "T3": 3.0}))
    assert one["spread"]["format"] is None
    assert "one prompt format" in one["format_reason"]
    two = clustered_disparity(
        cells({"T1": 1.0, "T2": 2.0, "T3": 3.0}, fmt="plain")
        + cells({"T1": 3.0, "T2": 4.0, "T3": 5.0}, fmt="bulleted")
    )
    fmt = two["spread"]["format"]
    assert fmt["n_levels"] == 2
    assert fmt["range"] == pytest.approx(2.0)  # format means 2.0 and 4.0
    assert two["format_reason"] is None
    assert two["n_cells"] == 6


def test_unusable_cells_are_dropped_and_counted():
    cs = cells({"T1": 1.0, "T2": 2.0, "T3": 3.0}) + [
        {"template": "T4", "value": float("nan")},
        {"template": None, "value": 1.0},
        {"template": "T5", "value": True},
    ]
    r = clustered_disparity(cs)
    assert r["n_cells_supplied"] == 6 and r["n_dropped"] == 3 and r["n_templates"] == 3


def test_invalid_arguments_are_refused():
    with pytest.raises(ValueError):
        clustered_disparity([], alpha=1.5)
    with pytest.raises(ValueError):
        clustered_disparity([], min_templates=1)


def test_cluster_power_counts_clusters_not_repeats():
    p = cluster_power(6)
    expected = (stats.t.ppf(0.975, 5) + stats.t.ppf(0.8, 5)) / math.sqrt(6)
    assert p["mde_sd"] == pytest.approx(expected)
    assert p["binding_clusters"] == 6 and p["df"] == 5
    # More templates, smaller detectable difference.
    assert cluster_power(12)["mde_sd"] < p["mde_sd"]
    # Three or more name pairs bind when they are fewer than the templates.
    q = cluster_power(10, 3)
    assert q["inference_clusters"] == "template+names" and q["binding_clusters"] == 3
    assert cluster_power(10, 2)["binding_clusters"] == 10
    assert cluster_power(1)["mde_sd"] is None
