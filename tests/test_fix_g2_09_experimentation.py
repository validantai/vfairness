"""G2-09 fix wave: operations.experimentation.

What the second examiner proved, each pinned with a healthy control and sabotaged
(record: ``docs/surface-grading-2026-12-01-fix-g2-09.json``):

* detect_heterogeneous_effects / run_full_analysis read ``design_type`` and
  ``cluster_column`` nowhere, so a CLUSTER design with no effect read significant
  in 23 of 30 seeds. Tests and intervals are now taken over clusters.
* spillover_detection tested control ROWS of pure against mixed clusters, so any
  cluster difference read as spillover (19 of 40 seeds with none).
* temporal_stability_check split tied timestamps across bins by row order and
  dropped rows with no timestamp in silence.
* mediation_analysis published step verdicts beside effects nobody measured (an
  infinite outcome).
* compute_pareto_frontier made every variant optimal when no variant had a metric;
  ParetoPoint.to_dict passed pd.NA to the JSON boundary; to_report_sections
  embedded bare NaN.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.exceptions import ConfigurationError
from vfairness.operations.experimentation.analysis import ExperimentAnalysis, ParetoPoint
from vfairness.operations.experimentation.experiment import (
    DesignType,
    ExperimentConfig,
    FairnessExperiment,
)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _cluster_frames(seed, effect=0.0, n_clusters=10, rows=40):
    """Whole clusters randomised: clusters 0..4 treated, a cluster effect N(0, 1)."""
    rng = np.random.default_rng(seed)
    rows_out = []
    for c in range(n_clusters):
        u = rng.normal(0, 1)
        treated = c < n_clusters // 2
        for i in range(rows):
            rows_out.append(
                {
                    "cl": c,
                    "g": "f" if i % 2 else "m",
                    "t": int(treated),
                    "y": u + rng.normal(0, 1) + (effect if treated else 0.0),
                }
            )
    df = pd.DataFrame(rows_out)
    return df[df.t == 0].drop(columns="t"), df[df.t == 1].drop(columns="t")


def _cluster_config(seed=0, **kw):
    return ExperimentConfig(
        design_type=DesignType.CLUSTER, cluster_column="cl", n_bootstrap=50, random_state=seed, **kw
    )


# ===========================================================================
# CLUSTER designs are analysed by cluster.
# ===========================================================================


def test_a_cluster_design_with_no_effect_rejects_at_about_alpha():
    """Measured before: overall p < 0.05 in 23 of 30 seeds (353 of 500). After, over
    500 seeds: 22 of 500 (0.044); here 120 seeds, nominal 6."""
    hits = 0
    for seed in range(120):
        c, t = _cluster_frames(seed)
        r = _quiet(
            FairnessExperiment(c, t, ["g"], "y", config=_cluster_config(seed)).run_full_analysis
        )
        assert math.isfinite(r.overall_p_value)
        hits += r.overall_p_value < 0.05
    assert hits <= 13, hits  # 0.108; the row-level test gave about 85 here


def test_control_a_cluster_design_with_a_real_effect_is_detected():
    """Healthy control: a treatment effect of 2.5 cluster sd is found."""
    hits = 0
    for seed in range(40):
        c, t = _cluster_frames(seed, effect=2.5)
        r = _quiet(
            FairnessExperiment(c, t, ["g"], "y", config=_cluster_config(seed)).run_full_analysis
        )
        hits += r.overall_p_value < 0.05
    assert hits >= 32, hits


def test_the_cluster_p_value_is_welch_on_cluster_totals():
    """Recomputed independently: the cluster test is the randomisation test over
    the assignment of whole clusters (Welch's t from the G2-R fix, the pooled t
    from G2-R2, the randomisation test since G2-R3, 2026-12-01: the pooled t
    failed at unequal cluster sizes; the name is kept for the wave files)."""
    from tests.test_fix_g2r3_stats_experiments import cluster_values, reference_p

    c, t = _cluster_frames(3, effect=0.7)
    r = _quiet(FairnessExperiment(c, t, ["g"], "y", config=_cluster_config(3)).run_full_analysis)

    def _ref(tf, cf):
        rows_t = [g.y.to_numpy(float) for _, g in tf.groupby("cl")]
        rows_c = [g.y.to_numpy(float) for _, g in cf.groupby("cl")]
        m, s = cluster_values(rows_t + rows_c)
        return reference_p(m, s, [True] * len(rows_t) + [False] * len(rows_c))

    assert r.overall_p_value == pytest.approx(_ref(t, c), abs=1e-12)
    assert r.overall_effect == pytest.approx(t.y.mean() - c.y.mean(), abs=1e-12)
    assert r.metadata["inference"] == "cluster_means" and r.metadata["cluster_column"] == "cl"
    for e in r.intersection_effects:
        raw = _ref(t[t.g == e.intersection[0]], c[c.g == e.intersection[0]])
        # fdr over two intersections: adjusted p is at least the raw one.
        assert e.p_value >= raw - 1e-12
    # The interval is taken over clusters: wider than a row bootstrap would draw.
    lo, hi = r.overall_ci
    row_se = math.sqrt(t.y.var() / len(t) + c.y.var() / len(c))
    assert hi - lo > 2 * 1.96 * row_se


def test_control_a_simple_design_is_unchanged():
    """SIMPLE_AB keeps Welch on rows, recomputed with scipy."""
    c, t = _cluster_frames(4, effect=0.7)
    cfg = ExperimentConfig(n_bootstrap=50, random_state=4)
    r = _quiet(FairnessExperiment(c, t, ["g"], "y", config=cfg).run_full_analysis)
    assert r.overall_p_value == pytest.approx(
        stats.ttest_ind(t.y, c.y, equal_var=False).pvalue, rel=1e-9
    )
    assert r.metadata["inference"] == "independent_rows"
    assert all(math.isfinite(v) for v in r.power_results.values())


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda c, t, cfg: (c, t, ExperimentConfig(design_type=DesignType.CLUSTER)), "needs"),
        (lambda c, t, cfg: (c.drop(columns="cl"), t, cfg), "not a column"),
        (
            lambda c, t, cfg: (
                c.assign(cl=c.cl.astype(object).where(np.arange(len(c)) > 3)),
                t,
                cfg,
            ),
            "no 'cl'",
        ),
        (lambda c, t, cfg: (c.assign(cl=c.cl.replace({5: 0})), t, cfg), "BOTH arms"),
    ],
)
def test_a_cluster_design_that_cannot_be_analysed_by_cluster_is_refused(mutate, match):
    c, t = _cluster_frames(1)
    c, t, cfg = mutate(c, t, _cluster_config(1))
    with pytest.raises(ConfigurationError, match=match):
        _quiet(FairnessExperiment(c, t, ["g"], "y", config=cfg).run_full_analysis)


def test_an_arm_of_one_cluster_has_no_test_and_no_interval():
    c, t = _cluster_frames(2)
    t = t[t.cl == 0]
    r, msgs = _caught(
        FairnessExperiment(
            c, t, ["g"], "y", config=_cluster_config(2, min_group_size=5)
        ).run_full_analysis
    )
    assert math.isnan(r.overall_p_value) and all(math.isnan(b) for b in r.overall_ci)
    assert all(e.significant is None for e in r.intersection_effects)
    assert r.heterogeneity_detected is None
    assert any("single cluster" in m for m in msgs)


def test_power_is_not_computed_from_rows_in_a_cluster_design():
    c, t = _cluster_frames(5)
    exp = FairnessExperiment(c, t, ["g"], "y", config=_cluster_config(5))
    power, msgs = _caught(exp.calculate_intersectional_power, effect_size=0.5, min_group_size=10)
    assert all(math.isnan(v) for v in power.values())
    assert any("intra-cluster correlation" in m for m in msgs)
    r = _quiet(exp.run_full_analysis)
    assert all(e.powered is None for e in r.intersection_effects)


def test_the_report_names_the_inference():
    c, t = _cluster_frames(6)
    exp = FairnessExperiment(c, t, ["g"], "y", config=_cluster_config(6))
    res = _quiet(exp.run_full_analysis)
    content = _quiet(ExperimentAnalysis(res, experiment=exp).to_report_sections)[-1]["content"]
    assert (
        "Design: cluster\nInference: randomisation test over the assignment of whole "
        "clusters (studentized difference of mean cluster means), by 'cl' "
        "(each cluster weighs equally)\n" in content
    )


# ===========================================================================
# spillover_detection compares clusters.
# ===========================================================================


def _spill_frames(seed, n_pure, n_mixed, shift=0.0, rows=40):
    rng = np.random.default_rng(seed)
    out = []
    for c in range(n_pure + n_mixed):
        u = rng.normal(0, 0.5)
        mixed = c >= n_pure
        for i in range(rows):
            treated = int(mixed and i % 2 == 0)
            y = u + rng.normal(0, 1) + (shift if mixed and not treated else 0.0)
            out.append({"cl": c, "g": "f", "t": treated, "y": y})
    df = pd.DataFrame(out)
    return df[df.t == 0].drop(columns="t"), df[df.t == 1].drop(columns="t")


def _spill(c, t):
    exp = FairnessExperiment(
        c, t, ["g"], "y", config=ExperimentConfig(n_bootstrap=50, min_group_size=1)
    )
    return _caught(ExperimentAnalysis(None, experiment=exp).spillover_detection, "cl")


def test_spillover_with_none_present_is_detected_at_about_alpha():
    """Measured before: 19 of 40 seeds (5 against 5 clusters), 215 of 500. After: 27 of
    500 (0.054); here 120 seeds, nominal 6."""
    hits = sum(bool(_spill(*_spill_frames(s, 5, 5))[0]["spillover_detected"]) for s in range(120))
    assert hits <= 13, hits


def test_control_real_spillover_is_detected():
    """484 of 500 seeds after the fix with a shift of 1.5 on mixed-cluster controls."""
    hits = sum(
        bool(_spill(*_spill_frames(s, 5, 5, shift=1.5))[0]["spillover_detected"]) for s in range(40)
    )
    assert hits >= 34, hits


def test_the_spillover_test_is_welch_on_cluster_means():
    # The pooled t from G2-R2, the cluster randomisation test since G2-R3
    # (2026-12-01); the name is kept for the wave files.
    from tests.test_fix_g2r3_stats_experiments import cluster_values, reference_p

    c, t = _spill_frames(9, 4, 3, shift=0.4)
    out, _ = _spill(c, t)
    means = c.groupby("cl").y.mean()
    m, s = cluster_values([g.y.to_numpy(float) for _, g in c.groupby("cl")])
    assert out["p_value"] == pytest.approx(reference_p(m, s, [k >= 4 for k in range(7)]), abs=1e-6)
    assert out["pure_control_mean"] == pytest.approx(means[means.index < 4].mean(), abs=1e-6)
    assert (out["n_pure_clusters"], out["n_mixed_clusters"]) == (4, 3)


def test_one_cluster_a_side_is_no_verdict():
    """Measured before: 1 pure against 1 mixed cluster, detected in 22 of 40 seeds."""
    out, msgs = _spill(*_spill_frames(0, 1, 1))
    assert out["spillover_detected"] is None and math.isnan(out["p_value"])
    assert "Fewer than two clusters" in out["note"]
    assert any("could not check" in m.lower() for m in msgs)


# ===========================================================================
# temporal_stability_check bins by time.
# ===========================================================================


def _days(seed=0, effect=0.5, days=(1, 2, 3), per_day=200):
    rng = np.random.default_rng(seed)

    def arm(treated):
        d = np.repeat(days, per_day)
        return pd.DataFrame(
            {"day": d, "g": "f", "y": 3 * d + effect * treated + rng.normal(0, 0.3, d.size)}
        )

    return arm(0), arm(1)


def _temporal(c, t, **kw):
    exp = FairnessExperiment(c, t, ["g"], "y", config=ExperimentConfig(n_bootstrap=50))
    return _caught(ExperimentAnalysis(None, experiment=exp).temporal_stability_check, "day", **kw)


def test_tied_timestamps_share_a_period():
    """Measured before, 3 days and a constant effect of 0.5: effects [0.47, 3.45, 0.57,
    3.53, 0.46], the day-to-day drift published as treatment effects."""
    c, t = _days()
    res, msgs = _temporal(c, t, n_periods=5)
    expected = [float(t.y[t.day == d].mean() - c.y[c.day == d].mean()) for d in (1, 2, 3)]
    assert res.periods == ["P1", "P2", "P3"]
    assert res.effects_over_time == pytest.approx(expected, abs=1e-12)
    assert any("ties" in m for m in msgs)


def test_rows_without_a_timestamp_are_counted_and_named():
    """Measured before: 111 treatment rows with no timestamp and outcome +5 dropped,
    no count anywhere in the result."""
    c, t = _days()
    t = t.astype({"day": float})
    t.loc[t.index[:111], "day"] = np.nan
    t.loc[t.index[:111], "y"] += 5
    res, msgs = _temporal(c, t, n_periods=3)
    assert res.n_rows_without_time == 111
    assert res.to_dict()["n_rows_without_time"] == 111
    assert any("111 of 1200 row(s) carry NO 'day' value" in m for m in msgs)
    kept = t[t.day.notna()]
    assert res.effects_over_time[0] == pytest.approx(
        kept.y[kept.day == 1].mean() - c.y[c.day == 1].mean(), abs=1e-12
    )


def test_control_continuous_time_with_a_real_trend_is_found():
    rng = np.random.default_rng(11)
    ts = rng.uniform(0, 100, 600)
    c = pd.DataFrame({"day": ts, "g": "f", "y": rng.normal(0, 0.3, 600)})
    ts2 = rng.uniform(0, 100, 600)
    t = pd.DataFrame({"day": ts2, "g": "f", "y": 0.05 * ts2 + rng.normal(0, 0.3, 600)})
    res, _ = _temporal(c, t, n_periods=5)
    assert res.n_periods_measured == 5 and res.is_stable is False
    assert res.n_rows_without_time == 0


# ===========================================================================
# mediation_analysis: no verdict from an unmeasured effect.
# ===========================================================================


def _mediation_frames(seed=1, n=100):
    rng = np.random.default_rng(seed)

    def arm(treated):
        return pd.DataFrame(
            {"g": "f", "m": rng.normal(treated, 1, n), "y": rng.normal(treated, 1, n)}
        )

    return arm(0), arm(1)


def _mediate(c, t):
    exp = FairnessExperiment(c, t, ["g"], "y", config=ExperimentConfig(n_bootstrap=50))
    return _caught(ExperimentAnalysis(None, experiment=exp).mediation_analysis, "m")


@pytest.mark.parametrize("column,value", [("y", np.inf), ("y", -np.inf), ("m", np.inf)])
def test_an_infinite_value_is_dropped_like_a_missing_one(column, value):
    """Measured before, one inf outcome in 200 rows: every effect null and steps False,
    True, True, False; an inf mediator: step 2 False from a NaN fit."""
    c, t = _mediation_frames()
    clean_c, clean_t = c.copy(), t.drop(index=0)
    t.loc[0, column] = value
    res, msgs = _mediate(c, t)
    ref, _ = _mediate(clean_c, clean_t)
    assert res.to_dict() == ref.to_dict()
    assert all(v is not None for v in res.steps_satisfied.values())
    assert math.isfinite(res.total_effect)
    assert any("infinite" in m for m in msgs)


def test_a_step_with_no_test_is_none_not_false(monkeypatch):
    """A p-value that is not a number decides no step."""
    c, t = _mediation_frames()
    monkeypatch.setattr(
        ExperimentAnalysis, "_ols_coef", staticmethod(lambda x, y: (0.4, float("nan")))
    )
    res, _ = _mediate(c, t)
    assert res.steps_satisfied["step1_treatment_to_outcome"] is None
    assert res.steps_satisfied["step2_treatment_to_mediator"] is None
    assert math.isnan(res.proportion_mediated)


# ===========================================================================
# Pareto frontier, ParetoPoint, report sections.
# ===========================================================================


def test_variants_with_no_metric_are_not_optimal():
    """Measured before: {'A': {}, 'B': {}} -> both optimal, no warning."""
    a = ExperimentAnalysis(None)
    pts, msgs = _caught(a.compute_pareto_frontier, {"A": {}, "B": {}})
    assert [p.is_pareto_optimal for p in pts] == [None, None]
    assert any("none of the 2 variant(s) carries any metric" in m for m in msgs)
    # Control: measured variants are ranked as before.
    pts = _quiet(a.compute_pareto_frontier, {"A": {"acc": 0.9}, "B": {"acc": 0.5}})
    assert [p.is_pareto_optimal for p in pts] == [True, False]


def test_a_numpy_bool_is_not_a_metric_value():
    """Measured before: np.True_ read as 1.0, A optimal and dominating B."""
    pts = _quiet(
        ExperimentAnalysis(None).compute_pareto_frontier,
        {"A": {"acc": np.True_}, "B": {"acc": 0.5}},
    )
    assert pts[0].is_pareto_optimal is None and pts[0].missing_metrics == ["acc"]
    assert pts[1].is_pareto_optimal is True


def test_pareto_point_writes_pd_na_as_null():
    """Measured before: TypeError: Object of type NAType is not JSON serializable."""
    pts = _quiet(
        ExperimentAnalysis(None).compute_pareto_frontier, {"A": {"acc": pd.NA}, "B": {"acc": 0.5}}
    )
    out = json.loads(json.dumps([p.to_dict() for p in pts], allow_nan=False))
    assert out[0]["metrics"] == {"acc": None} and out[1]["metrics"] == {"acc": 0.5}
    point = ParetoPoint("C", {"x": float("nan"), "y": 0.1234567})
    assert point.to_dict()["metrics"] == {"x": None, "y": 0.123457}


def test_report_sections_are_strict_json_with_keys_kept():
    """Measured before: ValueError: Out of range float values are not JSON compliant."""
    rng = np.random.default_rng(2)

    def arm(shift):
        rows = [{"g": g, "y": rng.normal(shift, 1)} for g in ("f", "m") for _ in range(40)]
        return pd.DataFrame(rows + [{"g": "x", "y": rng.normal(shift, 1)}])

    exp = FairnessExperiment(
        arm(0), arm(1), ["g"], "y", config=ExperimentConfig(n_bootstrap=100, min_group_size=1)
    )
    res = _quiet(exp.run_full_analysis)
    sections = _quiet(ExperimentAnalysis(res, experiment=exp).to_report_sections)
    json.dumps(sections, allow_nan=False)
    data = next(s for s in sections if s["title"] == "Intersectional Treatment Effects")["data"]
    x = next(r for r in data if r["intersection"] == "('x',)")
    assert x["p_value"] is None and x["ci_lower"] is None and "effect_size_d" in x
    f = next(r for r in data if r["intersection"] == "('f',)")
    assert math.isfinite(f["p_value"]) and math.isfinite(f["cate"])
