"""G-15: how much group-wise label error or selection would overturn a finding."""

from __future__ import annotations

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics._statistics import (
    katz_ratio_ci,
    newcombe_difference_ci,
)
from vfairness.evaluation.vfairness_metrics.fragility import _interval, finding_fragility
from vfairness.evaluation.vfairness_metrics.robustness import sensitivity_analysis
from vfairness.exceptions import ConfigurationError


def _frame(fav_a: int, n_a: int, fav_b: int, n_b: int):
    y = np.r_[np.ones(fav_a), np.zeros(n_a - fav_a), np.ones(fav_b), np.zeros(n_b - fav_b)]
    g = np.array(["A"] * n_a + ["B"] * n_b)
    return y, g


def _library_interval(metric, xf, nf, xr, nr):
    if metric == "selection_rate_difference":
        r = newcombe_difference_ci(xf, nf, xr, nr)
    else:
        r = katz_ratio_ci(xf, nf, xr, nr)
    return r.lower_bound, r.upper_bound


@pytest.mark.parametrize("metric", ["selection_rate_difference", "selection_rate_ratio"])
def test_vectorised_interval_equals_the_library_interval(metric):
    from statistics import NormalDist

    z = NormalDist().inv_cdf(0.975)
    rng = np.random.default_rng(0)
    for _ in range(400):
        nf, nr = (int(v) for v in rng.integers(1, 250, 2))
        xf, xr = int(rng.integers(0, nf + 1)), int(rng.integers(0, nr + 1))
        if metric == "selection_rate_ratio" and xf == 0 and xr == 0:
            continue
        lo, hi = _library_interval(metric, xf, nf, xr, nr)
        _e, l2, h2 = _interval(metric, [xf], [nf], [xr], [nr], z)
        assert l2[0] == pytest.approx(lo, rel=1e-9, abs=1e-12)
        assert h2[0] == pytest.approx(hi, rel=1e-9, abs=1e-12)


def _holds(metric, side, bound, xf, nf, xr, nr):
    lo, hi = _library_interval(metric, xf, nf, xr, nr)
    return hi < bound if side == "below" else lo > bound


@pytest.mark.parametrize(
    "metric,bound",
    [
        ("selection_rate_difference", 0.0),
        ("selection_rate_ratio", 1.0),
        ("selection_rate_ratio", 0.8),
    ],
)
@pytest.mark.parametrize("counts", [(180, 300, 120, 300), (90, 120, 30, 80), (400, 1000, 60, 250)])
def test_tipping_points_are_the_smallest_counts(metric, bound, counts):
    fav_a, n_a, fav_b, n_b = counts
    y, g = _frame(*counts)
    res = finding_fragility(y, g, favourable=1, bound=bound, metric=metric)
    if res["status"] == "not_a_finding":
        lo, hi = _library_interval(metric, fav_b, n_b, fav_a, n_a)
        assert lo <= bound or hi >= bound
        return
    assert res["status"] == "measured"
    assert res["focal_group"] == "B" and res["reference_group"] == "A"
    side = res["side"]
    for f in res["label_flips"]:
        k = f["tipping_count"]
        if k is None:
            continue
        step = 1 if f["to"] == "favourable" else -1
        if f["role"] == "focal":
            before = (fav_b + step * (k - 1), n_b, fav_a, n_a)
            at = (fav_b + step * k, n_b, fav_a, n_a)
        else:
            before = (fav_b, n_b, fav_a + step * (k - 1), n_a)
            at = (fav_b, n_b, fav_a + step * k, n_a)
        assert _holds(metric, side, bound, *before)
        assert not _holds(metric, side, bound, *at)
        assert f["tipping_share"] == pytest.approx(k / f["n_labels"])
    u = res["unobserved_cases"]
    m = u["tipping_count"]
    assert m is not None
    assert _holds(metric, side, bound, fav_b + m - 1, n_b + m - 1, fav_a, n_a)
    assert not _holds(metric, side, bound, fav_b + m, n_b + m, fav_a, n_a)
    assert str(m) in res["statement"]


def test_statement_reads_as_a_tipping_point():
    y, g = _frame(180, 300, 120, 300)
    res = finding_fragility(y, g, favourable=1, bound=0.0, metric="selection_rate_difference")
    t = res["label_flip_tipping"]
    assert res["statement"].startswith("The finding about group B against A holds unless")
    assert f"{t['tipping_count']} or more" in res["statement"]
    assert "unfavourable labels should have been favourable" in res["statement"]


def test_a_finding_above_the_bound_moves_the_other_way():
    y, g = _frame(100, 300, 200, 300)  # B favoured
    res = finding_fragility(
        y, g, favourable=1, bound=1.0, focal="B", reference="A", metric="selection_rate_ratio"
    )
    assert res["status"] == "measured"
    assert res["side"] == "above"
    assert res["reference_basis"] == "declared"
    moves = {(f["role"], f["from"], f["to"]) for f in res["label_flips"]}
    assert moves == {
        ("focal", "favourable", "unfavourable"),
        ("reference", "unfavourable", "favourable"),
    }
    assert res["unobserved_cases"]["outcome"] == "unfavourable"


def test_no_finding_means_nothing_to_overturn():
    y, g = _frame(150, 300, 148, 300)
    res = finding_fragility(y, g, favourable=1, bound=1.0)
    assert res["status"] == "not_a_finding"
    assert res["label_flips"] == [] and res["unobserved_cases"] is None


def test_favourable_value_is_read_as_given():
    y, g = _frame(180, 300, 120, 300)
    flipped = finding_fragility(1 - y, g, favourable=0, bound=1.0)
    plain = finding_fragility(y, g, favourable=1, bound=1.0)
    assert (
        flipped["label_flip_tipping"]["tipping_count"]
        == plain["label_flip_tipping"]["tipping_count"]
    )
    missing = finding_fragility(y, g, favourable="approved", bound=1.0)
    assert missing["status"] == "could_not_check"
    assert "does not occur" in missing["reason"]


def test_refusals():
    y, g = _frame(180, 300, 120, 300)
    with pytest.raises(ConfigurationError):
        finding_fragility(y, g, favourable=1, bound=1.0, metric="odds_ratio")
    with pytest.raises(ConfigurationError):
        finding_fragility(y, g, favourable=1, bound=float("nan"))
    with pytest.raises(ConfigurationError):
        finding_fragility(y[:-1], g, favourable=1, bound=1.0)
    same = finding_fragility(y, g, favourable=1, bound=1.0, focal="A", reference="A")
    assert same["status"] == "could_not_check"
    absent = finding_fragility(y, g, favourable=1, bound=1.0, focal="C")
    assert absent["status"] == "could_not_check"


def test_planted_label_noise_is_overturned_by_undoing_it():
    # Clean data with no gap; 15% of B's favourable labels flipped to
    # unfavourable. Wherever that creates a finding, undoing the flips must
    # overturn it, so the tipping count is at most the number flipped.
    found = within = 0
    for seed in range(80):
        rng = np.random.default_rng(seed)
        n = 1000
        g = rng.choice(["A", "B"], n)
        y = (rng.random(n) < 0.5).astype(int)
        clean_holds = finding_fragility(
            y, g, favourable=1, bound=0.0, metric="selection_rate_difference"
        )["status"]
        flip = (g == "B") & (y == 1) & (rng.random(n) < 0.15)
        y_noisy = np.where(flip, 0, y)
        res = finding_fragility(
            y_noisy, g, favourable=1, bound=0.0, metric="selection_rate_difference"
        )
        if res["status"] != "measured" or clean_holds == "measured":
            continue
        found += 1
        focal = next(f for f in res["label_flips"] if f["role"] == "focal")
        within += int(focal["tipping_count"] is not None and focal["tipping_count"] <= flip.sum())
    assert found >= 40
    assert within == found


def test_sensitivity_group_label_noise_flips_one_group_one_way():
    rng = np.random.default_rng(1)
    g = np.array(["A"] * 500 + ["B"] * 500)
    y = (rng.random(1000) < 0.5).astype(int)

    def rate_b(pred, attr):
        return float(pred[attr == "B"].mean())

    def rate_a(pred, attr):
        return float(pred[attr == "A"].mean())

    res_b = sensitivity_analysis(
        y,
        g,
        rate_b,
        perturbation_type="group_label_noise",
        perturbation_rate=0.2,
        n_iterations=20,
        random_state=0,
        noise_group="B",
        noise_direction="unfavourable_to_favourable",
    )
    n_unfav_b = int(((g == "B") & (y == 0)).sum())
    expected = rate_b(y, g) + int(n_unfav_b * 0.2) / 500
    assert res_b.mean_perturbed == pytest.approx(expected)
    assert res_b.std_perturbed == pytest.approx(0.0, abs=1e-12)
    res_a = sensitivity_analysis(
        y,
        g,
        rate_a,
        perturbation_type="group_label_noise",
        perturbation_rate=0.2,
        n_iterations=20,
        random_state=0,
        noise_group="B",
        noise_direction="unfavourable_to_favourable",
    )
    assert res_a.max_deviation == pytest.approx(0.0, abs=1e-12)
    down = sensitivity_analysis(
        y,
        g,
        rate_b,
        perturbation_type="group_label_noise",
        perturbation_rate=0.2,
        n_iterations=5,
        random_state=0,
        noise_group="B",
        noise_direction="favourable_to_unfavourable",
    )
    assert down.mean_perturbed < rate_b(y, g)


def test_sensitivity_group_label_noise_refusals():
    g = np.array(["A"] * 50 + ["B"] * 50)
    y = np.r_[np.ones(50), np.ones(49), np.zeros(1)].astype(int)

    def metric(pred, attr):
        return float(pred[attr == "B"].mean())

    with pytest.warns(UserWarning, match="flipped NOTHING"):
        res = sensitivity_analysis(
            y,
            g,
            metric,
            perturbation_type="group_label_noise",
            perturbation_rate=0.5,
            noise_group="B",
            noise_direction="unfavourable_to_favourable",
        )
    assert res.is_robust is None
    with pytest.warns(UserWarning, match="does not occur"):
        res = sensitivity_analysis(
            y,
            g,
            metric,
            perturbation_type="group_label_noise",
            perturbation_rate=0.5,
            noise_group="C",
            noise_direction="unfavourable_to_favourable",
        )
    assert res.is_robust is None
    with pytest.raises(ValueError):
        sensitivity_analysis(
            y,
            g,
            metric,
            perturbation_type="group_label_noise",
            noise_group="B",
            noise_direction="sideways",
        )
    with pytest.raises(ValueError):
        sensitivity_analysis(
            y,
            g,
            metric,
            perturbation_type="group_label_noise",
            noise_direction="favourable_to_unfavourable",
        )


# --- Pulse: a fragility block beside each gap, context only ----------------------


def test_pulse_per_variable_rows_get_a_fragility_block():
    from vfairness.operations.pulse.orchestrator import _attach_fragility

    y, g = _frame(180, 300, 120, 300)
    row = {
        "attribute": "sex",
        "ciMethod": "newcombe_hybrid_score",
        "referenceGroup": "A",
        "worstGroup": "B",
        "gap": 0.2,
        "significant": True,
    }
    before = dict(row)
    untested = {"attribute": "age", "ciMethod": None, "referenceGroup": "x", "worstGroup": "y"}
    _attach_fragility([row, untested], {"sex": (g, y), "age": (g, y)})
    assert {k: row[k] for k in before} == before
    assert "fragility" not in untested
    f = row["fragility"]
    direct = finding_fragility(
        y, g, favourable=1, bound=0.0, metric="selection_rate_difference", focal="B", reference="A"
    )
    assert f["status"] == "measured"
    assert f["labelFlipTipping"]["count"] == direct["label_flip_tipping"]["tipping_count"]
    assert f["unobservedCases"]["count"] == direct["unobserved_cases"]["tipping_count"]
    assert f["plain"] == direct["statement"]


def test_pulse_label_base_rate_rows_carry_fragility():
    from vfairness.operations.pulse.orchestrator import _label_base_rates

    y, g = _frame(180, 300, 120, 300)
    blocks = _label_base_rates([("sex", g, y)], 20)
    rows = {r["group"]: r for r in blocks[0]["groups"]} if "groups" in blocks[0] else None
    assert rows is not None
    focal = next(r for r in rows.values() if r.get("gapVsReference") is not None)
    assert focal["fragility"]["status"] == "measured"
    assert focal["fragility"]["labelFlipTipping"]["count"] > 0


# --- full_audit: every outcome finding carries its tipping points -----------------


def _audit_frame(seed: int = 0, n: int = 2000):
    import pandas as pd

    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n)
    y = (rng.random(n) < np.where(g == "A", 0.6, 0.45)).astype(int)
    return pd.DataFrame({"g": g, "approved": y, "x": rng.normal(size=n)})


def test_full_audit_attaches_fragility_to_outcome_findings():
    import warnings

    from vfairness.preprocessing.bias_detection import BiasDetector

    df = _audit_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = BiasDetector(df, ["g"], outcome_column="approved").full_audit()
    outcome = [f for f in rep.disparity_findings if f.disparity_type.value == "outcome"]
    assert outcome
    f = outcome[0]
    direct = finding_fragility(
        df["approved"].to_numpy(),
        df["g"].to_numpy(),
        favourable=1,
        bound=0.0,
        metric="selection_rate_difference",
        focal="B",
        reference="A",
        confidence_level=0.95,
    )
    assert f.fragility["status"] == "measured"
    assert (
        f.fragility["label_flip_tipping"]["tipping_count"]
        == direct["label_flip_tipping"]["tipping_count"]
    )
    assert (
        f.fragility["unobserved_cases"]["tipping_count"]
        == direct["unobserved_cases"]["tipping_count"]
    )
    assert "before the multiple-comparison correction" in f.fragility["basis"]
    assert rep.to_dict()["disparity_findings"][0]["fragility"]["status"] == "measured"


def test_full_audit_fragility_reads_the_declared_favourable_value():
    import warnings

    from vfairness.preprocessing.bias_detection import BiasDetector

    df = _audit_frame(seed=1)
    df["defaulted"] = 1 - df["approved"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = BiasDetector(
            df, ["g"], outcome_column="defaulted", favourable_values={"defaulted": 0}
        ).full_audit()
    f = next(f for f in rep.disparity_findings if f.feature == "defaulted")
    assert f.disadvantaged_group == "B"
    assert f.fragility["status"] == "measured"
    assert f.fragility["focal_group"] == "B"
    assert f.fragility["favourable_value"] == 0
