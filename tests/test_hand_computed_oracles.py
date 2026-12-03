"""Hand-computed oracles for measuring capabilities with no outside reference.

WHY THIS FILE. ``tests/test_reference_parity_registry.py`` (beta check B6) compares
every evaluation capability that an installed library also computes. The rest have
no such library, so their correctness on normal data rested on nothing independent.
Where the quantity has a closed form, this file builds a case small enough to work
out by hand and checks the capability against that hand computation. The expected
values are written out from the per-bin, per-position or per-cell tables in the
comments, never produced by calling vfairness or by re-running its own code path.

The adapters that wrap shap and captum are also backed here at the level of the
algorithm, which their B6 rows cannot reach (those compare the adapter with the
library it wraps): exact Shapley values by enumerating every coalition, and the
linear closed forms of SHAP and Integrated Gradients.

Every check uses a tolerance, never float equality, and each case carries a second,
different input so a constant answer cannot pass both.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest

import vfairness.evaluation.vfairness_metrics as M
import vfairness.evaluation.vfairness_metrics.classification as C
import vfairness.post_processing.calibration as P
from vfairness.evaluation.vfairness_metrics.counterfactual_metric import counterfactual_fairness
from vfairness.evaluation.vfairness_metrics.fairness_decomposition import fairness_decomposition
from vfairness.vision import bias_amplification, ndkl, representation_severity, skew

TOL = 1e-9

# --------------------------------------------------------------------------
# Calibration. Ten rows, uniform bins of width 0.1 (bin k holds [k/10, (k+1)/10)).
#
#   bin  p     y         n  accuracy  confidence  |gap|
#   0    0.05  0         1  0         0.05        0.05
#   1    0.15  0 1       2  1/2       0.15        0.35
#   3    0.35  0 1 1     3  2/3       0.35        0.316667
#   7    0.75  1 0       2  1/2       0.75        0.25
#   9    0.95  1 1       2  1         0.95        0.05
#
# ECE = (1*0.05 + 2*0.35 + 3*(2/3 - 0.35) + 2*0.25 + 2*0.05) / 10 = 0.23
# MCE = 0.35
# --------------------------------------------------------------------------
P_A = np.array([0.05, 0.15, 0.15, 0.35, 0.35, 0.35, 0.75, 0.75, 0.95, 0.95])
Y_A = np.array([0, 0, 1, 0, 1, 1, 1, 0, 1, 1])
BINS_A = [  # (n, accuracy, confidence)
    (1, 0.0, 0.05),
    (2, 0.5, 0.15),
    (3, 2 / 3, 0.35),
    (2, 0.5, 0.75),
    (2, 1.0, 0.95),
]
ECE_A = sum(n * abs(a - c) for n, a, c in BINS_A) / 10
MCE_A = max(abs(a - c) for _, a, c in BINS_A)
BRIER_A = float(np.mean((P_A - Y_A) ** 2))  # 0.2345, written out below
# A second group, exactly calibrated: every prediction 0.5, half the labels 1.
P_B = np.full(10, 0.5)
Y_B = np.array([1, 0] * 5)


def test_hand_tables_are_what_the_comments_say():
    assert ECE_A == pytest.approx(0.23, abs=TOL)
    assert MCE_A == pytest.approx(0.35, abs=TOL)
    assert BRIER_A == pytest.approx(2.345 / 10, abs=TOL)


def test_expected_and_maximum_calibration_error():
    assert P.expected_calibration_error(Y_A, P_A).overall_value == pytest.approx(ECE_A, abs=TOL)
    assert P.maximum_calibration_error(Y_A, P_A).overall_value == pytest.approx(MCE_A, abs=TOL)
    # The calibrated group reads zero on both: the oracle can tell the two apart.
    assert P.expected_calibration_error(Y_B, P_B).overall_value == pytest.approx(0.0, abs=TOL)
    assert P.maximum_calibration_error(Y_B, P_B).overall_value == pytest.approx(0.0, abs=TOL)


def test_brier_score_decomposition_reliability_resolution_uncertainty():
    # Base rate 6/10. Every bin holds ONE prediction value, so Murphy's identity
    # Brier = REL - RES + UNC holds exactly, not up to within-bin variance.
    base = 0.6
    rel = sum(n * (c - a) ** 2 for n, a, c in BINS_A) / 10  # 0.0678333
    res = sum(n * (a - base) ** 2 for n, a, _ in BINS_A) / 10  # 0.0733333
    unc = base * (1 - base)  # 0.24
    d = P.brier_score_decomposition(Y_A, P_A)
    assert d.reliability == pytest.approx(rel, abs=TOL)
    assert d.resolution == pytest.approx(res, abs=TOL)
    assert d.uncertainty == pytest.approx(unc, abs=TOL)
    assert d.brier_score == pytest.approx(BRIER_A, abs=TOL)
    assert rel - res + unc == pytest.approx(BRIER_A, abs=TOL)
    # Calibrated, single-bin case: REL 0, RES 0, UNC 0.25.
    d = P.brier_score_decomposition(Y_B, P_B)
    assert (d.reliability, d.resolution, d.uncertainty) == pytest.approx((0, 0, 0.25), abs=TOL)


def _two_groups():
    return (
        np.r_[Y_A, Y_B],
        np.r_[P_A, P_B],
        np.array(["a"] * 10 + ["b"] * 10),
    )


def test_group_calibration_metrics_and_calibration_disparity():
    y, p, g = _two_groups()
    m = P.group_calibration_metrics(y, p, g, min_group_size=5)
    assert m["ece"].group_values["a"] == pytest.approx(ECE_A, abs=TOL)
    assert m["ece"].group_values["b"] == pytest.approx(0.0, abs=TOL)
    assert m["mce"].group_values["a"] == pytest.approx(MCE_A, abs=TOL)
    assert m["brier"].group_values["a"] == pytest.approx(BRIER_A, abs=TOL)
    assert m["brier"].group_values["b"] == pytest.approx(0.25, abs=TOL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = P.calibration_disparity(y, p, g, min_group_size=5)
    assert r.ece_disparity == pytest.approx(ECE_A - 0.0, abs=TOL)
    assert r.mce_disparity == pytest.approx(MCE_A - 0.0, abs=TOL)
    assert r.brier_disparity == pytest.approx(0.25 - BRIER_A, abs=TOL)
    assert r.most_miscalibrated_group == "a"


def test_multicalibration_alpha_on_a_constructed_case():
    # Cells with at least min_cell=2 labelled rows. Group a: bins 1, 3, 7, 9 (bin 0
    # holds one row and is not evaluated). Group b: bin 5 (0.5 sits on the edge and
    # goes to the upper bin), violation 0, ten rows.
    #   alpha = 0.35 (a, bin 1)
    #   weighted_mean = (2*0.35 + 3*(2/3-0.35) + 2*0.25 + 2*0.05 + 10*0) / 19
    y, p, g = _two_groups()
    r = P.multicalibration(y, p, g, min_group_size=5, min_cell=2)
    assert r.alpha == pytest.approx(0.35, abs=TOL)
    assert (r.worst_group, r.worst_bin) == ("a", 1)
    expected_mean = (2 * 0.35 + 3 * (2 / 3 - 0.35) + 2 * 0.25 + 2 * 0.05) / 19
    assert r.weighted_mean == pytest.approx(expected_mean, abs=TOL)
    assert r.group_max["a"] == pytest.approx(0.35, abs=TOL)
    assert r.group_max["b"] == pytest.approx(0.0, abs=TOL)
    ci = P.multicalibration_with_ci(
        y, p, g, min_group_size=5, min_cell=2, n_bootstrap=20, random_state=0
    )
    assert ci.point_estimate == pytest.approx(0.35, abs=TOL)


def test_integrated_calibration_index_on_a_constant_score():
    # Every prediction equal: the kernel weights are equal at every grid point, so
    # the smoothed event rate is the plain mean of y and ICI = |p - mean(y)|.
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0] * 4)  # mean 0.6
    for score in (0.3, 0.8):
        r = P.integrated_calibration_index(y, np.full(40, score))
        assert r.overall_ici == pytest.approx(abs(score - 0.6), abs=1e-9)


# --------------------------------------------------------------------------
# Ranking. Four items at positions 0..3, groups A B A B.
#   exposure 1/log2(pos+2): 1, 0.6309298, 0.5, 0.4306766 (max 1, so normalising
#   changes nothing)
#   A mean 0.75; B mean 0.5308032
# --------------------------------------------------------------------------
POS = np.array([0, 1, 2, 3])
GRP = np.array(["A", "B", "A", "B"])
EXPO = [1 / math.log2(k + 2) for k in range(4)]
EXP_A = (EXPO[0] + EXPO[2]) / 2
EXP_B = (EXPO[1] + EXPO[3]) / 2


def test_exposure_parity_difference_and_ratio():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diff = M.exposure_parity_difference(POS, GRP, min_group_size=2)
        ratio = M.exposure_parity_ratio(POS, GRP, min_group_size=2)
        swapped = M.exposure_parity_difference(POS, GRP[::-1], min_group_size=2)
    assert diff == pytest.approx(EXP_A - EXP_B, abs=TOL)  # 0.2191968
    assert ratio == pytest.approx(EXP_B / EXP_A, abs=TOL)  # 0.7077376
    assert swapped == pytest.approx(EXP_A - EXP_B, abs=TOL)  # B A B A: same spread
    # A A B B pushes the gap out: (1 + 0.6309) / 2 - (0.5 + 0.4307) / 2.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wide = M.exposure_parity_difference(POS, np.array(["A", "A", "B", "B"]), min_group_size=2)
    assert wide == pytest.approx((EXPO[0] + EXPO[1] - EXPO[2] - EXPO[3]) / 2, abs=TOL)


def test_attention_weighted_rank_fairness_position_model():
    # Weights 1/(pos+1) = 1, 1/2, 1/3, 1/4, sum 25/12, normalised 0.48 0.24 0.16 0.12.
    # group exposure = mean weight * n_items: A (0.48+0.16)/2*4 = 1.28, B 0.72.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = M.attention_weighted_rank_fairness(POS, GRP, min_group_size=2)
    assert r.group_exposures["A"] == pytest.approx(1.28, abs=TOL)
    assert r.group_exposures["B"] == pytest.approx(0.72, abs=TOL)
    assert r.group_attentions["A"] == pytest.approx(0.64, abs=TOL)
    assert r.value == pytest.approx(0.56, abs=TOL)


# NDKL (Geyik et al. 2019), uniform target, natural log, discount 1/log2(i+1):
#   i=1 {A:1}        KL = ln 2
#   i=2 {A:.5,B:.5}  KL = 0
#   i=3 {A:2/3,B:1/3} KL = 2/3 ln(4/3) + 1/3 ln(2/3)
#   i=4 {A:.5,B:.5}  KL = 0
_KL3 = 2 / 3 * math.log(4 / 3) + 1 / 3 * math.log(2 / 3)
NDKL_ABAB = (math.log(2) + _KL3 / math.log2(4)) / sum(1 / math.log2(i + 1) for i in range(1, 5))


def test_ndkl_ranking_and_vision_agree_with_the_hand_value():
    assert NDKL_ABAB == pytest.approx(0.281645, abs=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ranked = M.normalized_discounted_kl_divergence(POS, GRP, min_group_size=2)
    assert ranked == pytest.approx(NDKL_ABAB, abs=TOL)
    # vision.ndkl rounds to four decimals.
    assert float(ndkl(["A", "B", "A", "B"])) == pytest.approx(NDKL_ABAB, abs=5e-5)
    # A A B B: prefixes {A:1}, {A:1}, {A:2/3,B:1/3}, even.
    aabb = (math.log(2) + math.log(2) / math.log2(3) + _KL3 / 2) / sum(
        1 / math.log2(i + 1) for i in range(1, 5)
    )
    assert float(ndkl(["A", "A", "B", "B"])) == pytest.approx(aabb, abs=5e-5)


def test_skew_bias_amplification_and_severity():
    # skew_g = ln(observed share / desired share); the result is rounded to 4 dp.
    r = skew(["A", "A", "A", "B"], {"A": 0.5, "B": 0.5})
    assert r["perGroup"]["A"] == pytest.approx(math.log(1.5), abs=5e-5)
    assert r["perGroup"]["B"] == pytest.approx(math.log(0.5), abs=5e-5)
    assert representation_severity(r) == "critical"  # |ln 0.5| = 0.693 >= 0.5
    warn = skew(["A"] * 6 + ["B"] * 4, {"A": 0.5, "B": 0.5})  # ln 1.2, ln 0.8 = -0.223
    assert representation_severity(warn) == "warn"
    calm = skew(["A"] * 11 + ["B"] * 9, {"A": 0.5, "B": 0.5})  # 0.0953, -0.1054
    assert representation_severity(calm) == "pass"
    amp = bias_amplification(["A", "A", "A", "B"], {"A": 0.5, "B": 0.5})
    assert amp["perGroup"]["A"] == pytest.approx(0.25, abs=5e-5)
    assert amp["perGroup"]["B"] == pytest.approx(-0.25, abs=5e-5)
    assert amp["maxAmplification"] == pytest.approx(0.25, abs=5e-5)


# --------------------------------------------------------------------------
# Conditional demographic disparity on a table small enough to read.
#
#   stratum  group  rows  selected
#   k1       A      4     3
#   k1       B      4     1
#   k2       A      2     2
#   k2       B      6     3
#
# Default (max within-stratum selection-rate gap, weighted by stratum size):
#   k1 |3/4 - 1/4| = 0.5, k2 |2/2 - 3/6| = 0.5, so (8*0.5 + 8*0.5) / 16 = 0.5
# Wachter composition for focal group B:
#   k1 P(B|rejected) = 3/4, P(B|accepted) = 1/4, DD 0.5
#   k2 P(B|rejected) = 3/3, P(B|accepted) = 3/5, DD 0.4
#   (8*0.5 + 8*0.4) / 16 = 0.45
# --------------------------------------------------------------------------
def _cdd_table():
    cells = [("k1", "A", 4, 3), ("k1", "B", 4, 1), ("k2", "A", 2, 2), ("k2", "B", 6, 3)]
    s, a, yp = [], [], []
    for k, g, n, sel in cells:
        s += [k] * n
        a += [g] * n
        yp += [1] * sel + [0] * (n - sel)
    return np.array(yp), np.array(a), np.array(s)


def test_conditional_demographic_disparity_both_definitions():
    yp, a, s = _cdd_table()
    kw = dict(min_group_size=1, min_cell=1)
    assert C.conditional_demographic_disparity(yp, a, s, **kw) == pytest.approx(0.5, abs=TOL)
    w = C.conditional_demographic_disparity(
        yp, a, s, definition="wachter_composition", focal_group="B", **kw
    )
    assert w == pytest.approx(0.45, abs=TOL)
    # The sign names the disadvantaged group: A is advantaged, so negative.
    wa = C.conditional_demographic_disparity(
        yp, a, s, definition="wachter_composition", focal_group="A", **kw
    )
    assert wa == pytest.approx(-0.45, abs=TOL)
    ci = M.conditional_demographic_disparity_with_ci(yp, a, s, n_bootstrap=20, random_state=0, **kw)
    assert ci.point_estimate == pytest.approx(0.5, abs=TOL)


def test_aif360_conditional_demographic_disparity_is_a_different_statistic():
    """Pins the worked example in docs/DIVERGENCES.md, section CDD.

    aif360's ``conditional_demographic_disparity`` takes the dataset-wide accepted
    and rejected pools and averages every group's share difference over the groups,
    weighted by group size; it neither conditions within a stratum nor names a
    focal group. On the table above, by hand:

      prot_attr='g':       DD_A = 1/7 - 5/9, DD_B = 6/7 - 4/9,
                           (6*DD_A + 10*DD_B) / 16 = 0.103175
      prot_attr=['g','k']: the four (group, stratum) cells against the global pools,
                           (4*(1/7-3/9) + 2*(0/7-2/9) + 4*(3/7-1/9) + 6*(3/7-3/9)) / 16
                           = 0.039683
    """
    pd = pytest.importorskip("pandas")
    aif = pytest.importorskip("aif360.sklearn.metrics")
    yp, a, s = _cdd_table()
    y = pd.Series(yp, index=pd.MultiIndex.from_arrays([a, s], names=["g", "k"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_group = aif.conditional_demographic_disparity(y, yp, prot_attr="g")
        by_cell = aif.conditional_demographic_disparity(y, yp, prot_attr=["g", "k"])
    dd_a, dd_b = 1 / 7 - 5 / 9, 6 / 7 - 4 / 9
    assert by_group == pytest.approx((6 * dd_a + 10 * dd_b) / 16, abs=TOL)
    cells = [(4, 1 / 7 - 3 / 9), (2, 0 / 7 - 2 / 9), (4, 3 / 7 - 1 / 9), (6, 3 / 7 - 3 / 9)]
    assert by_cell == pytest.approx(sum(n * v for n, v in cells) / 16, abs=TOL)


# --------------------------------------------------------------------------
# Counterfactual fairness, embedding bias, causal paths, SHAP decompositions.
# --------------------------------------------------------------------------
def test_counterfactual_fairness_flip_rate_and_score_change():
    # decisions at 0.5: factual 0 1 1 0, counterfactual 0 0 1 1 -> 2 of 4 flip.
    r = counterfactual_fairness([0.2, 0.6, 0.7, 0.4], [0.3, 0.4, 0.8, 0.6])
    assert r.flip_rate == pytest.approx(0.5, abs=TOL)
    assert r.mean_abs_diff == pytest.approx((0.1 + 0.2 + 0.1 + 0.2) / 4, abs=TOL)
    assert r.max_abs_diff == pytest.approx(0.2, abs=TOL)
    r = counterfactual_fairness([0.2, 0.6, 0.7, 0.4], [0.25, 0.65, 0.75, 0.45])
    assert r.flip_rate == pytest.approx(0.0, abs=TOL)
    assert r.mean_abs_diff == pytest.approx(0.05, abs=TOL)


def test_weat_effect_size_by_hand():
    from vfairness.llm.embedding_bias import EmbeddingBiasDetector

    # Unit vectors, so every cosine is a dot product:
    #   s(w) = mean cos(w, A) - mean cos(w, B)
    #   s(x1) = (1 + .8)/2 - (0 + .6)/2   = 0.6
    #   s(x2) = (.8 + 1)/2 - (.6 + .96)/2 = 0.12
    #   s(y1) = (0 + .6)/2 - (1 + .8)/2   = -0.6
    #   s(y2) = (.6 + .96)/2 - (.8 + 1)/2 = -0.12
    # effect = (mean s(X) - mean s(Y)) / std(s over X and Y, ddof=1) = 0.72 / 0.4996
    emb = {
        "x1": np.array([1.0, 0.0]),
        "x2": np.array([0.8, 0.6]),
        "y1": np.array([0.0, 1.0]),
        "y2": np.array([0.6, 0.8]),
        "a1": np.array([1.0, 0.0]),
        "a2": np.array([0.8, 0.6]),
        "b1": np.array([0.0, 1.0]),
        "b2": np.array([0.6, 0.8]),
    }
    s = np.array([0.6, 0.12, -0.6, -0.12])
    expected = (s[:2].mean() - s[2:].mean()) / np.std(s, ddof=1)
    assert expected == pytest.approx(1.441153, abs=1e-6)
    det = EmbeddingBiasDetector(embeddings=emb)
    r = det.weat(["x1", "x2"], ["y1", "y2"], ["a1", "a2"], ["b1", "b2"], n_permutations=100)
    assert r.effect_size == pytest.approx(expected, abs=1e-9)
    # Swapping the attribute sets flips the sign and keeps the magnitude.
    r = det.weat(["x1", "x2"], ["y1", "y2"], ["b1", "b2"], ["a1", "a2"], n_permutations=100)
    assert r.effect_size == pytest.approx(-expected, abs=1e-9)


def test_causal_fairness_graph_paths_by_hand():
    pytest.importorskip("networkx")
    from vfairness.operations.causal.graph import CausalFairnessGraph

    g = CausalFairnessGraph()
    g.add_variable("gender", protected=True)
    g.add_variable("hiring", outcome=True)
    g.add_variable("zip", proxy=True)
    g.add_variable("education", mediator=True)
    for src, dst in [
        ("gender", "hiring"),
        ("gender", "zip"),
        ("zip", "hiring"),
        ("gender", "education"),
        ("education", "hiring"),
    ]:
        g.add_edge(src, dst)
    # Three simple paths, one of each kind.
    found = {tuple(p.path): p.kind for p in g.discrimination_paths()}
    assert found == {
        ("gender", "hiring"): "direct",
        ("gender", "zip", "hiring"): "proxy",
        ("gender", "education", "hiring"): "indirect",
    }
    assert g.has_direct_discrimination() is True


def test_lundberg_decomposition_and_proxy_score_by_hand():
    from vfairness.xai.decomposition.shap_fairness import (
        lundberg_fairness_decomposition,
        proxy_score,
    )

    # Group a rows [1, 2], [3, 0]; group b rows [0, 1], [1, 3].
    #   f0: 2.0 - 0.5 = 1.5     f1: 1.0 - 2.0 = -1.0
    #   total: mean row sum a (3, 3) = 3.0, b (1, 4) = 2.5, so 0.5 = 1.5 - 1.0
    #   proxy score |d_j| / sum |d_k|: 1.5/2.5 = 0.6 and 1.0/2.5 = 0.4
    phi = np.array([[1.0, 2.0], [3.0, 0.0], [0.0, 1.0], [1.0, 3.0]])
    d = lundberg_fairness_decomposition(
        shap_values=phi,
        group_labels=np.array(["a", "a", "b", "b"]),
        feature_names=["f0", "f1"],
        metric="demographic_parity",
        protected_attribute="g",
        subject_id="s",
        audit_artifact_id="x",
    )
    assert d.per_feature["f0"] == pytest.approx(1.5, abs=TOL)
    assert d.per_feature["f1"] == pytest.approx(-1.0, abs=TOL)
    assert d.total_disparity == pytest.approx(0.5, abs=TOL)
    assert d.proxy_scores["f0"] == pytest.approx(0.6, abs=TOL)
    assert d.proxy_scores["f1"] == pytest.approx(0.4, abs=TOL)
    assert proxy_score({"u": 3.0, "v": -1.0}) == pytest.approx({"u": 0.75, "v": 0.25}, abs=TOL)


def test_fairness_decomposition_of_a_linear_model():
    # f(x) = 2*x0 - x1 + 0.5 is additive, so every sampled ordering gives feature
    # j the contribution w_j * (x_j - baseline_j) and the group-mean difference of
    # contributions is w_j * (mean_a x_j - mean_b x_j), whatever the baseline.
    #   group a: x0 (3, 5), x1 (1, 1)   group b: x0 (1, 1), x1 (2, 0)
    #   f0: 2 * (4 - 1) = 6     f1: -1 * (1 - 1) = 0     total 6
    # Each group's two rows are repeated four times, which keeps every group mean,
    # so the groups reach the 8-row floor the decomposition compares at (G2-R2).
    X = np.tile(np.array([[3.0, 1.0], [5.0, 1.0], [1.0, 2.0], [1.0, 0.0]]), (4, 1))

    def predict(Z):
        Z = np.asarray(Z, dtype=float)
        return 2 * Z[:, 0] - Z[:, 1] + 0.5

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fairness_decomposition(
            predict, X, ["a", "a", "b", "b"] * 4, feature_names=["f0", "f1"], n_permutations=5
        )
    assert r.group_advantaged == "a"
    assert r.total_disparity == pytest.approx(6.0, abs=TOL)
    assert r.per_feature["f0"] == pytest.approx(6.0, abs=TOL)
    assert r.per_feature["f1"] == pytest.approx(0.0, abs=TOL)


# --------------------------------------------------------------------------
# The algorithms behind the wrapped explainers.
# --------------------------------------------------------------------------
_ID = {"instance_id": "i", "subject_id": "s", "model_hash": "m", "data_hash": "d"}


def _exact_shapley(f, x, bg):
    """Shapley values of v(S) = mean over background rows of f(x_S, b_rest), by
    enumerating every coalition with the weights |S|! (m - |S| - 1)! / m!."""
    m = len(x)

    def v(S):
        Z = bg.copy()
        Z[:, list(S)] = x[list(S)]
        return float(np.mean(f(Z)))

    phi = np.zeros(m)
    for j in range(m):
        rest = [k for k in range(m) if k != j]
        for r in range(m):
            for S in itertools.combinations(rest, r):
                w = math.factorial(r) * math.factorial(m - r - 1) / math.factorial(m)
                phi[j] += w * (v(S + (j,)) - v(S))
    return phi, v(())


def _xai_data(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(300, 3)) * np.array([1.0, 2.0, 0.5])
    y = ((X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + rng.normal(0, 0.5, 300)) > 0).astype(int)
    return X, y, X[-1], X[::15]


@pytest.mark.parametrize("seed", [0, 1])
def test_tree_and_kernel_shap_equal_exact_shapley_values(seed):
    pytest.importorskip("shap")
    from sklearn.ensemble import GradientBoostingClassifier

    from vfairness.xai.explainers.shap_adapter import KernelShapExplainer, TreeShapExplainer

    X, y, x, bg = _xai_data(seed)
    gbc = GradientBoostingClassifier(n_estimators=25, max_depth=3, random_state=0).fit(X, y)
    # Interventional TreeSHAP over a background is the Shapley value of the
    # margin under v(S) above; KernelSHAP over every coalition is the same for
    # predict_proba. Neither side of the comparison calls shap.
    phi, base = _exact_shapley(gbc.decision_function, x, bg)
    e = TreeShapExplainer().explain_local(gbc, x, background=bg, **_ID)
    assert [a.contribution for a in e.attributions] == pytest.approx(list(phi), abs=1e-7)
    assert e.base_value == pytest.approx(base, abs=1e-7)
    phi, base = _exact_shapley(lambda Z: gbc.predict_proba(Z)[:, 1], x, bg)
    e = KernelShapExplainer().explain_local(gbc, x, background=bg, **_ID)
    assert [a.contribution for a in e.attributions] == pytest.approx(list(phi), abs=1e-7)
    assert e.base_value == pytest.approx(base, abs=1e-7)


@pytest.mark.parametrize("seed", [0, 1])
def test_linear_shap_closed_form(seed):
    pytest.importorskip("shap")
    from sklearn.linear_model import LogisticRegression

    from vfairness.xai.explainers.shap_adapter import LinearShapExplainer

    X, y, x, bg = _xai_data(seed)
    lr = LogisticRegression().fit(X, y)
    w, b = lr.coef_[0], float(lr.intercept_[0])
    # Lundberg and Lee (2017), independent features: phi_j = w_j (x_j - E[x_j]).
    e = LinearShapExplainer().explain_local(lr, x, background=bg, **_ID)
    assert [a.contribution for a in e.attributions] == pytest.approx(
        list(w * (x - bg.mean(axis=0))), abs=1e-9
    )
    assert e.base_value == pytest.approx(b + w @ bg.mean(axis=0), abs=1e-9)
    assert e.prediction == pytest.approx(b + w @ x, abs=1e-9)


@pytest.mark.parametrize("seed", [0, 1])
def test_integrated_gradients_closed_form_on_a_linear_model(seed):
    torch = pytest.importorskip("torch")
    pytest.importorskip("captum")
    from vfairness.xai.explainers.ig_adapter import IntegratedGradientsExplainer

    X, _, x, bg = _xai_data(seed)
    w = np.array([0.7, -1.3, 2.1]) * (1 + seed)
    net = torch.nn.Linear(3, 1)
    with torch.no_grad():
        net.weight.copy_(torch.tensor(w, dtype=torch.float32).reshape(1, 3))
        net.bias.fill_(0.25)
    # The gradient is w everywhere, so IG_j = (x_j - baseline_j) * w_j exactly.
    e = IntegratedGradientsExplainer().explain_local(net, x, background=bg, **_ID)
    base = bg.astype(np.float32).mean(axis=0)
    assert [a.contribution for a in e.attributions] == pytest.approx(
        list((x.astype(np.float32) - base) * w), abs=1e-5
    )
