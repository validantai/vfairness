"""G2-R3 fix wave: cluster experiments are tested by randomisation.

What the G2-R3 examiners proved (record:
``docs/surface-grading-2026-12-01-fix-g2r3-stats.json``):

* detect_heterogeneous_effects / run_full_analysis: the pooled t on cluster means
  held its level only when both arms' clusters were alike in size. With 2 treated
  clusters of 10 rows against 10 control clusters of 300 the overall test
  rejected 0.116 with no effect, and the heterogeneity test 0.449; 2 of 40 rows
  against 10 of 200 reported heterogeneity in 0.255 of no-effect runs.
* spillover_detection: the same pooled t read 10 pure-control clusters against 2
  mixed clusters whose rows were 90% treated as spillover in 0.239 of runs with
  none (a mixed cluster's control mean rests on 4 rows).

Both now use one randomisation test over the assignment of whole clusters,
``experiment._cluster_randomisation_test``. Its p-value is recomputed here by an
independent enumeration of the assignments, its interval is checked by inverting
that enumeration, and its level is measured on the examiners' own designs.
"""

from __future__ import annotations

import itertools
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.experimentation.analysis import ExperimentAnalysis, _inference_line
from vfairness.operations.experimentation.experiment import (
    DesignType,
    ExperimentConfig,
    FairnessExperiment,
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# An independent reference: every assignment enumerated, plain Python per
# assignment, written from the method's definition rather than from the code.
# ---------------------------------------------------------------------------


def cluster_values(rows_by_cluster):
    """Means and sampling variances of clusters given their rows."""
    means = [float(np.mean(r)) for r in rows_by_cluster]
    ss = sum(float(np.sum((np.asarray(r) - np.mean(r)) ** 2)) for r in rows_by_cluster)
    dof = sum(len(r) - 1 for r in rows_by_cluster)
    sigma2 = ss / dof if dof > 0 else 0.0
    return means, [sigma2 / len(r) for r in rows_by_cluster]


def _statistics(m, s, treated_set):
    k = len(m)
    t_idx = [j for j in range(k) if j in treated_set]
    c_idx = [j for j in range(k) if j not in treated_set]
    mt = sum(m[j] for j in t_idx) / len(t_idx)
    mc = sum(m[j] for j in c_idx) / len(c_idx)
    d = mt - mc
    ss_t = sum((m[j] - mt) ** 2 for j in t_idx)
    ss_c = sum((m[j] - mc) ** 2 for j in c_idx)
    tau2 = max((ss_t + ss_c) / (k - 2) - sum(s) / k, 0.0)
    v_model = (
        sum(s[j] + tau2 for j in t_idx) / len(t_idx) ** 2
        + sum(s[j] + tau2 for j in c_idx) / len(c_idx) ** 2
    )
    v_welch = ss_t / ((len(t_idx) - 1) * len(t_idx)) + ss_c / ((len(c_idx) - 1) * len(c_idx))

    def _ratio(v):
        if v > 0:
            return d / math.sqrt(v)
        return 0.0 if d == 0 else math.copysign(math.inf, d)

    return _ratio(v_model), _ratio(v_welch)


def reference_p(m, s, treated, shift=0.0):
    """Randomisation p by full enumeration; the larger of the two when precision differs."""
    m = [float(v) - (shift if t else 0.0) for v, t in zip(m, treated)]
    k = len(m)
    observed = {j for j in range(k) if treated[j]}
    obs = _statistics(m, s, observed)
    every = [_statistics(m, s, set(c)) for c in itertools.combinations(range(k), len(observed))]
    p_model = sum(abs(a[0]) >= abs(obs[0]) * (1 - 1e-9) for a in every) / len(every)
    p_welch = sum(abs(a[1]) >= abs(obs[1]) * (1 - 1e-9) for a in every) / len(every)
    unequal = max(s) > 2.0 * min(s) if min(s) > 0 else max(s) > 0
    return max(p_model, p_welch) if unequal else p_model


def _arms_by_cluster(frame_t, frame_c, column="y"):
    rows_t = [g[column].to_numpy(float) for _, g in frame_t.groupby("cl")]
    rows_c = [g[column].to_numpy(float) for _, g in frame_c.groupby("cl")]
    m, s = cluster_values(rows_t + rows_c)
    return m, s, [True] * len(rows_t) + [False] * len(rows_c)


# ---------------------------------------------------------------------------
# Designs, generated as the examiners did (one cluster effect per cluster).
# ---------------------------------------------------------------------------


def _frames(seed, sizes_t, sizes_c, tau=0.3, effect=0.0):
    rng = np.random.default_rng(seed)
    parts, cid = [], 0
    for arm, sizes in ((1, sizes_t), (0, sizes_c)):
        for n in sizes:
            y = rng.normal(0, tau) + (effect if arm else 0.0) + rng.normal(0, 1, n)
            g = np.where(np.arange(n) % 2, "f", "m")
            parts.append(pd.DataFrame({"cl": cid, "g": g, "t": arm, "y": y}))
            cid += 1
    df = pd.concat(parts, ignore_index=True)
    return df[df.t == 0].drop(columns="t"), df[df.t == 1].drop(columns="t")


def _run(c, t, seed=0, correction="none"):
    cfg = ExperimentConfig(
        design_type=DesignType.CLUSTER,
        cluster_column="cl",
        n_bootstrap=20,
        random_state=seed,
        min_group_size=2,
        correction_method=correction,
    )
    return _quiet(FairnessExperiment(c, t, ["g"], "y", config=cfg).run_full_analysis)


def _spill_frames(seed, n_pure, n_mixed, rows=40, share=0.9, tau=0.2, spill=0.0):
    rng = np.random.default_rng(seed)
    parts = []
    for k in range(n_pure + n_mixed):
        mixed = k >= n_pure
        treated = np.zeros(rows, bool)
        if mixed:
            treated[: int(round(share * rows))] = True
        y = rng.normal(0, tau) + (spill if mixed else 0.0) + rng.normal(0, 1, rows)
        parts.append(pd.DataFrame({"cl": k, "g": "f", "t": treated.astype(int), "y": y}))
    df = pd.concat(parts, ignore_index=True)
    return df[df.t == 0].drop(columns="t"), df[df.t == 1].drop(columns="t")


def _spill(c, t, seed=0):
    exp = FairnessExperiment(
        c,
        t,
        ["g"],
        "y",
        config=ExperimentConfig(n_bootstrap=20, min_group_size=1, random_state=seed),
    )
    return _caught(ExperimentAnalysis(None, experiment=exp).spillover_detection, "cl")


# ===========================================================================
# The p-value and the interval, recomputed.
# ===========================================================================


class TestTheClusterTestIsRecomputed:
    @pytest.mark.parametrize(
        "sizes_t,sizes_c,statistics",
        [
            ([10, 120, 10], [120, 10, 120, 10, 120, 10, 120, 10], "model and Welch"),
            ([40, 60, 50], [30, 45, 55, 60, 40, 35, 50, 45], "model"),
        ],
        ids=["sizes_10_to_120", "sizes_within_a_factor_of_2"],
    )
    def test_the_overall_and_per_intersection_p_values_are_the_enumerated_randomisation_test(
        self, sizes_t, sizes_c, statistics
    ):
        c, t = _frames(3, sizes_t, sizes_c, effect=0.7)
        r = _run(c, t, 3)
        m, s, treated = _arms_by_cluster(t, c)
        assert r.metadata["cluster_test_statistics"] == statistics
        assert r.overall_effect == pytest.approx(
            np.mean([v for v, w in zip(m, treated) if w])
            - np.mean([v for v, w in zip(m, treated) if not w]),
            abs=1e-12,
        )
        assert r.overall_p_value == pytest.approx(reference_p(m, s, treated), abs=1e-12)
        assert r.metadata["cluster_test_assignments"] == math.comb(11, 3)
        assert r.metadata["cluster_test_enumeration"] == "exact"
        assert "randomisation test" in r.metadata["cluster_test"]
        for e in r.intersection_effects:
            mi, si, ti = _arms_by_cluster(t[t.g == e.intersection[0]], c[c.g == e.intersection[0]])
            assert e.p_value == pytest.approx(reference_p(mi, si, ti), abs=1e-12)

    @pytest.mark.parametrize(
        "sizes_t,sizes_c,effect",
        [
            ([10, 120, 10], [120, 10, 120, 10, 120, 10, 120, 10], 0.7),
            ([40, 40], [40] * 10, 1.0),
            ([300, 300], [10] * 6, 0.4),
        ],
        ids=["unequal", "equal", "precise_small_arm"],
    )
    def test_the_interval_is_the_inverted_test(self, sizes_t, sizes_c, effect):
        """Just inside each bound the enumerated test accepts the shift; just
        outside it rejects. So 0 is outside the interval exactly when p < alpha."""
        c, t = _frames(5, sizes_t, sizes_c, effect=effect)
        r = _run(c, t, 5)
        m, s, treated = _arms_by_cluster(t, c)
        lo, hi = r.overall_ci
        assert lo < r.overall_effect < hi
        eps = 1e-5 * (hi - lo)
        assert reference_p(m, s, treated, shift=lo + eps) >= 0.05
        assert reference_p(m, s, treated, shift=lo - eps) < 0.05
        assert reference_p(m, s, treated, shift=hi - eps) >= 0.05
        assert reference_p(m, s, treated, shift=hi + eps) < 0.05
        assert (not lo <= 0.0 <= hi) == (r.overall_p_value < 0.05)

    def test_the_spillover_p_value_is_the_enumerated_randomisation_test(self):
        c, t = _spill_frames(9, 4, 3, share=0.5, spill=0.4)
        out, _ = _spill(c, t)
        rows = [g.y.to_numpy(float) for _, g in c.groupby("cl")]
        mixed = [k >= 4 for k in sorted(c.cl.unique())]
        m, s = cluster_values(rows)
        assert out["p_value"] == pytest.approx(reference_p(m, s, mixed), abs=1e-6)
        assert out["n_assignments"] == math.comb(7, 3)
        assert out["pure_control_mean"] == pytest.approx(np.mean(m[:4]), abs=1e-6)


# ===========================================================================
# The level, on the examiners' designs.
# ===========================================================================


class TestTheLevelHoldsOnTheExaminersDesigns:
    """MEASURED BEFORE (pooled t on cluster means, 1,000 no-effect runs each):
    E1 2 treated clusters of 10 rows v 10 control of 300: overall 0.116,
    heterogeneity 0.449; X1 2 of 40 v 10 of 200: heterogeneity 0.255; E8 treated
    [3, 60, 60, 60] v 20 of 60: overall 0.124. AFTER (1,000 runs, see the wave
    file): 0.000 to 0.06 on every one. Here fewer runs, bound 0.09."""

    @pytest.mark.parametrize(
        "sizes_t,sizes_c,tau",
        [([10, 10], [300] * 10, 0.3), ([3, 60, 60, 60], [60] * 20, 0.2)],
        ids=["E1_2x10_v_10x300", "E8_tiny_treated_cluster"],
    )
    def test_no_effect_rejects_at_about_alpha_overall(self, sizes_t, sizes_c, tau):
        rej = miss = 0
        n = 150
        for seed in range(n):
            r = _run(*_frames(10_000 + seed, sizes_t, sizes_c, tau=tau), seed)
            assert math.isfinite(r.overall_p_value)
            rej += r.overall_p_value < 0.05
            lo, hi = r.overall_ci
            miss += not (lo <= 0.0 <= hi)
            assert (not lo <= 0.0 <= hi) == (r.overall_p_value < 0.05)
        assert rej <= 0.09 * n and miss <= 0.09 * n, (rej, miss)

    @pytest.mark.parametrize(
        "sizes_t,sizes_c",
        [([10, 10], [300] * 10), ([40, 40], [200] * 10)],
        ids=["E1_2x10_v_10x300", "X1_2x40_v_10x200"],
    )
    def test_no_effect_reports_no_heterogeneity_at_about_alpha(self, sizes_t, sizes_c):
        n = 150
        het = sum(
            bool(_run(*_frames(10_000 + s, sizes_t, sizes_c), s).heterogeneity_detected)
            for s in range(n)
        )
        assert het <= 0.09 * n, het

    def test_a_precise_small_arm_does_not_reject_at_twice_alpha(self):
        """2 treated clusters of 300 rows against 10 control clusters of 10: the
        model statistic alone rejected 0.092 with no effect (its standard error
        then rests on a poorly estimated between-cluster variance); requiring the
        Welch statistic too, 0.02. 2 pure-control clusters against 10 mixed ones
        with 4 control rows each: 0.086 alone. Together 600 runs, bound 0.06."""
        rej = 0
        for seed in range(300):
            r = _run(*_frames(20_000 + seed, [300, 300], [10] * 10), seed)
            rej += r.overall_p_value < 0.05
            assert r.metadata["cluster_test_reason"] is None
        for seed in range(300):
            out, _ = _spill(*_spill_frames(seed, 2, 10))
            rej += bool(out["spillover_detected"])
        assert rej <= 36, rej


class TestSpilloverHoldsItsLevel:
    """MEASURED BEFORE (pooled t): 10 pure-control v 2 mixed clusters 90% treated
    0.239; 8 pure of 200 rows v 3 mixed of 40 rows 80% treated 0.215. AFTER
    (1,000 runs): see the wave file. Here 200 runs, bound 0.09."""

    @pytest.mark.parametrize("n_pure,n_mixed", [(10, 2), (8, 3)], ids=["S1_10v2", "S5_8v3"])
    def test_no_spillover_is_not_found_more_than_alpha(self, n_pure, n_mixed):
        hits = 0
        for seed in range(200):
            out, _ = _spill(*_spill_frames(seed, n_pure, n_mixed))
            assert out["spillover_detected"] is not None
            hits += out["spillover_detected"]
        assert hits <= 18, hits

    def test_control_real_spillover_is_found(self):
        hits = sum(
            bool(
                _spill(*_spill_frames(s, 6, 6, share=0.5, tau=0.3, spill=1.0))[0][
                    "spillover_detected"
                ]
            )
            for s in range(40)
        )
        assert hits >= 34, hits


# ===========================================================================
# Too few assignments, no spread: could not check, never "not significant".
# ===========================================================================


class TestADesignThatCannotReachAlphaIsCouldNotCheck:
    @pytest.mark.parametrize("k", [2, 3], ids=["2v2", "3v3"])
    def test_the_experiment_reports_could_not_check(self, k):
        c, t = _frames(1, [60] * k, [60] * k, effect=3.0)
        r, msgs = _caught(
            FairnessExperiment(
                c,
                t,
                ["g"],
                "y",
                config=ExperimentConfig(
                    design_type=DesignType.CLUSTER,
                    cluster_column="cl",
                    n_bootstrap=20,
                    random_state=0,
                    min_group_size=2,
                ),
            ).run_full_analysis
        )
        assert math.isnan(r.overall_p_value)
        assert all(math.isnan(b) for b in r.overall_ci)
        assert all(e.significant is None for e in r.intersection_effects)
        assert r.heterogeneity_detected is None
        reason = r.metadata["cluster_test_reason"]
        assert f"{math.comb(2 * k, k)} distinct assignment" in reason
        assert "smallest p-value" in reason
        assert any("could not be read in full" in m and "smallest p-value" in m for m in msgs)
        # The effect itself is still measured.
        assert r.overall_effect == pytest.approx(3.0, abs=1.0)
        json.dumps(r.to_dict(), allow_nan=False)

    def test_control_four_clusters_a_side_are_tested_and_find_a_real_effect(self):
        """4 v 4 has 70 assignments, so p can reach 2/70 = 0.029."""
        c, t = _frames(1, [60] * 4, [60] * 4, effect=3.0)
        r = _run(c, t, 1)
        assert r.overall_p_value == pytest.approx(2 / 70)
        assert r.overall_p_value < 0.05 and r.metadata["cluster_test_reason"] is None
        lo, hi = r.overall_ci
        assert lo > 0 and lo < 3.0 < hi

    def test_spillover_two_against_two_is_could_not_check(self):
        c, t = _spill_frames(0, 2, 2, share=0.5, spill=3.0)
        out, msgs = _spill(c, t)
        assert out["spillover_detected"] is None and math.isnan(out["p_value"])
        assert out["n_assignments"] == 6
        assert "6 distinct assignment" in out["note"]
        assert any("could not check" in m.lower() for m in msgs)

    def test_constant_outcomes_are_could_not_check(self):
        c, t = _frames(1, [20] * 4, [20] * 4)
        c, t = c.assign(y=1.0), t.assign(y=1.0)
        r, _ = _caught(
            FairnessExperiment(
                c,
                t,
                ["g"],
                "y",
                config=ExperimentConfig(
                    design_type=DesignType.CLUSTER, cluster_column="cl", n_bootstrap=20
                ),
            ).run_full_analysis
        )
        assert math.isnan(r.overall_p_value)
        assert "do not vary" in r.metadata["cluster_test_reason"]


# ===========================================================================
# Healthy controls: power and coverage, the Monte Carlo path, the report.
# ===========================================================================


def test_control_a_real_effect_is_found_and_covered():
    """P1 of the examiners: 2 v 10 clusters of 40, effect 1.0 (measured 0.903,
    interval miss 0.048 over 1,000 runs)."""
    found = cover = 0
    for seed in range(60):
        r = _run(*_frames(30_000 + seed, [40, 40], [40] * 10, effect=1.0), seed)
        found += r.overall_p_value < 0.05
        lo, hi = r.overall_ci
        cover += lo <= 1.0 <= hi
    assert found >= 46, found
    assert cover >= 52, cover


def test_many_clusters_are_drawn_at_random_and_reproducibly():
    c, t = _frames(4, [40] * 12, [40] * 12, effect=0.8)
    r1, r2 = _run(c, t, 4), _run(c, t, 4)
    assert r1.metadata["cluster_test_enumeration"] == "monte_carlo"
    assert r1.metadata["cluster_test_assignments"] == math.comb(24, 12)
    assert r1.overall_p_value == r2.overall_p_value
    assert r1.overall_p_value >= 1 / 10_000
    assert r1.overall_p_value < 0.05


def test_the_report_names_the_test_and_a_kept_result_keeps_its_own():
    c, t = _frames(6, [40] * 4, [40] * 4)
    r = _run(c, t, 6)
    assert _inference_line(r.metadata).startswith(
        "Inference: randomisation test over the assignment of whole clusters"
    )
    kept = {"inference": "cluster_means", "cluster_column": "cl"}
    assert _inference_line(kept) == (
        "Inference: pooled t on cluster means, by 'cl' (each cluster weighs equally)\n"
    )
