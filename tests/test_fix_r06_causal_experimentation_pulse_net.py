"""R-06 fix wave: causal, experimentation, Pulse, proxy chains and the egress guard.

Every defect below was reproduced by running it before the fix; each test names
what it measured and carries a healthy control, so a guard that refuses
everything cannot pass this file. No test here reaches the network: hostnames
are answered by a fake resolver and every connection goes to a loopback stub.

* ``scm_counterfactual_fairness``: one infinite outcome cell made every
  counterfactual NaN while the state read "measured" and the flip rate was the
  factual share above the threshold; one resample published a zero-width 95%
  interval.
* ``feedback_loop_simulation``: with two runs, equal rates were certified
  "amplifies" in 9 of 10 seeds; the spread of single runs is not amplification.
* ``spillover_detection``: an absent cluster id written '' or 'None' formed a
  pure-control cluster of its own (p 0.52 became 2.4e-05).
* ``detect_heterogeneous_effects``: an intersection with one row per arm had a
  bootstrap standard error of 0 and was weighted as an exact effect
  (heterogeneity in 39 of 40 seeds of equal shifts).
* ``domain_dag_template``: "sex is encoded in zip_code" for a zip tied to race.
* ``score_model_over_frame``: a ground truth named 'outcome' read as a decision,
  so the uploaded model was never scored.
* ``_measure_link``: infinite cells passed the 30-row floor.
* ``decompose_mediation``: no graph path gave total 0.0 and an indirect effect
  minted from it.
* ``validate_endpoint``: an IDNA-invalid hostname raised UnicodeError.
* Egress pins for behaviour that held but that no test would have caught
  regressing: allow_http and allow_loopback reaching every hop, the session
  closed, PinnedIPAdapter refusing a host it was not pinned to, and a redirect
  refusal naming the last hop.
"""

from __future__ import annotations

import datetime
import http.server
import json
import math
import socket
import ssl
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
import requests
import urllib3.util.connection as u3conn

from vfairness.exceptions import ConfigurationError
from vfairness.net import egress as E
from vfairness.net.egress import (
    GuardedSession,
    PinnedIPAdapter,
    RedirectRefusedError,
    SSRFError,
    guarded_post,
    validate_endpoint,
)
from vfairness.operations.causal.scm_counterfactual import (
    NO_CAUSAL_PATH,
    scm_counterfactual_fairness,
)
from vfairness.operations.experimentation.analysis import ExperimentAnalysis
from vfairness.operations.experimentation.experiment import ExperimentConfig, FairnessExperiment
from vfairness.operations.feedback_loop import feedback_loop_simulation


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# scm_counterfactual_fairness
# ---------------------------------------------------------------------------

SCM_EDGES = [("A", "M"), ("M", "Y"), ("A", "Y")]


def _scm_world(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, n)
    m = 1.0 * a + rng.normal(0, 1, n)
    y = 0.5 * a + 0.8 * m + rng.normal(0, 1, n)
    return pd.DataFrame({"A": a, "M": m, "Y": y})


class TestSCMInfiniteCellsAndResampleFloor:
    @pytest.mark.parametrize("column", ["Y", "M"])
    @pytest.mark.parametrize("value", [np.inf, -np.inf])
    @pytest.mark.parametrize("rows", [[0], [3, 50, 51]])
    def test_an_infinite_cell_is_left_out_and_named(self, column, value, rows):
        """Measured before the fix (one Y cell inf, threshold 1.0): state
        'measured', mean_change NaN, flip_rate 0.19553 = the factual share; an
        inf in M raised LinAlgError."""
        df = _scm_world()
        bad = df.copy()
        bad.loc[rows, column] = value
        r = scm_counterfactual_fairness(
            bad, SCM_EDGES, "A", "Y", 0, 1, threshold=1.0, n_bootstrap=0
        )
        # Recomputed on the frame without those rows: the same answer.
        ref = scm_counterfactual_fairness(
            df.drop(index=rows), SCM_EDGES, "A", "Y", 0, 1, threshold=1.0, n_bootstrap=0
        )
        assert r.state == "measured"
        assert math.isfinite(r.mean_change) and math.isfinite(r.flip_rate)
        assert r.mean_change == pytest.approx(ref.mean_change, rel=1e-9)
        assert r.flip_rate == pytest.approx(ref.flip_rate, rel=1e-9)
        assert r.n_rows == len(df) - len(rows)
        assert any(f"'{column}' ({len(rows)} of {len(df)} rows)" in n for n in r.notes)
        # The truth is 0.5 + 0.8 * 1 = 1.3 for every reference person.
        assert r.mean_change == pytest.approx(1.3, abs=0.3)
        json.dumps(r.to_dict(), allow_nan=False)

    def test_control_a_finite_frame_carries_no_note(self):
        r = scm_counterfactual_fairness(_scm_world(), SCM_EDGES, "A", "Y", 0, 1, n_bootstrap=0)
        assert r.notes == [] and r.n_rows == 400

    @pytest.mark.parametrize("n_bootstrap", [1, 2, 39])
    def test_a_resample_count_too_small_for_a_95_interval_is_refused(self, n_bootstrap):
        """Measured before the fix: n_bootstrap=1 gave mean_change_interval
        (1.2219, 1.2219) at confidence 0.95."""
        with pytest.raises(ConfigurationError, match="n_bootstrap must be 0 .* at least 40"):
            scm_counterfactual_fairness(
                _scm_world(), SCM_EDGES, "A", "Y", 0, 1, n_bootstrap=n_bootstrap
            )

    @pytest.mark.parametrize("confidence,floor", [(0.95, 40), (0.9, 20), (0.8, 10)])
    def test_control_the_floor_follows_the_confidence_and_is_accepted(self, confidence, floor):
        with pytest.raises(ConfigurationError):
            scm_counterfactual_fairness(
                _scm_world(),
                SCM_EDGES,
                "A",
                "Y",
                0,
                1,
                n_bootstrap=floor - 1,
                confidence=confidence,
            )
        r = scm_counterfactual_fairness(
            _scm_world(), SCM_EDGES, "A", "Y", 0, 1, n_bootstrap=floor, confidence=confidence
        )
        lo, hi = r.mean_change_interval
        assert lo < r.mean_change < hi and hi - lo > 0.01

    def test_too_few_usable_resamples_give_no_interval_and_say_why(self):
        # Two counterfactual-group rows among 202: about 4 in 10 resamples hold
        # fewer than two of them and are skipped.
        df = _scm_world(n=2000, seed=2)
        tiny = pd.concat([df[df.A == 0].head(200), df[df.A == 1].head(2)])
        r = scm_counterfactual_fairness(
            tiny, SCM_EDGES, "A", "Y", 0, 1, min_per_group=2, n_bootstrap=40, threshold=1.0
        )
        assert r.state == "measured" and math.isfinite(r.mean_change)
        assert r.mean_change_interval is None and r.flip_rate_interval is None
        assert any(n.startswith("No interval: only ") and "needs at least 40" in n for n in r.notes)

    def test_a_threshold_that_is_not_finite_is_refused_even_without_a_path(self):
        """Measured before the fix: the no-path answer echoed threshold NaN."""
        for bad in (float("nan"), float("inf"), "high"):
            with pytest.raises(ValueError, match="threshold"):
                scm_counterfactual_fairness(
                    _scm_world(), [("M", "Y")], "A", "Y", 0, 1, threshold=bad
                )
        r = scm_counterfactual_fairness(_scm_world(), [("M", "Y")], "A", "Y", 0, 1, threshold=1)
        assert r.state == NO_CAUSAL_PATH and r.threshold == 1.0

    def test_numpy_group_labels_serialise(self):
        r = scm_counterfactual_fairness(
            _scm_world(), SCM_EDGES, "A", "Y", np.int64(0), np.int64(1), n_bootstrap=0
        )
        d = json.loads(json.dumps(r.to_dict(), allow_nan=False))
        assert d["reference_value"] == 0 and d["counterfactual_value"] == 1


# ---------------------------------------------------------------------------
# feedback_loop_simulation
# ---------------------------------------------------------------------------


class TestFeedbackLoopVerdictUnderSimulationNoise:
    @pytest.mark.parametrize(
        "rates",
        [
            {"a": 0.4, "b": 0.4},
            {"a": 0.3, "b": 0.3, "c": 0.3},
            {"a": 0.1, "b": 0.1, "c": 0.1, "d": 0.1},
        ],
        ids=["two", "three", "four-low"],
    )
    def test_equal_rates_are_not_certified_amplifying(self, rates):
        """Measured before the fix: two runs certified 'amplifies' for equal
        rates in 9 of 10 seeds; read over single runs at 40 runs, three equal
        groups at 0.3 read 'amplifies' in 158 of 200 seeds. After it, at most 2 of
        200 for two to four groups (the one-tail nominal level is 2.5%)."""
        verdicts = [
            feedback_loop_simulation(rates, n_simulations=40, rounds=20, random_state=s).verdict
            for s in range(15)
        ]
        assert verdicts.count("amplifies") <= 1, verdicts

    def test_control_unequal_rates_still_amplify_and_the_correction_does_not(self):
        for s in range(4):
            r = feedback_loop_simulation(
                {"a": 0.6, "b": 0.3}, n_simulations=40, rounds=30, random_state=s
            )
            assert r.verdict == "amplifies"
            w = feedback_loop_simulation(
                {"a": 0.6, "b": 0.3},
                update="reweighted",
                n_simulations=40,
                rounds=30,
                random_state=s,
            )
            assert w.verdict == "does_not_amplify"

    def test_the_amplification_is_that_of_the_expected_share(self):
        r = feedback_loop_simulation(
            {"a": 0.6, "b": 0.3}, n_simulations=60, rounds=15, random_state=3
        )
        final = r.share_mean[-1]
        # Recomputed from the published mean shares and fair shares.
        gap = max(abs(final[g] - r.fair_share[g]) for g in r.groups)
        assert r.amplification == pytest.approx(gap - r.initial_gap, abs=1e-12)
        assert r.final_gap == pytest.approx(gap, abs=1e-12)
        lo, hi = r.amplification_interval
        assert lo <= r.amplification <= hi
        json.dumps(r.to_dict(), allow_nan=False)

    @pytest.mark.parametrize("n", [2, 10, 39])
    def test_fewer_runs_than_the_interval_needs_are_refused(self, n):
        with pytest.raises(ValueError, match="40 simulations"):
            feedback_loop_simulation({"a": 0.4, "b": 0.4}, n_simulations=n, rounds=5)
        with pytest.raises(ValueError, match="20 simulations"):
            feedback_loop_simulation(
                {"a": 0.4, "b": 0.4}, n_simulations=19, rounds=5, confidence=0.9
            )
        # CONTROL: the floor itself runs.
        assert (
            feedback_loop_simulation({"a": 0.4, "b": 0.4}, n_simulations=40, rounds=5).n_simulations
            == 40
        )

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"rounds": 1.9}, "rounds must be a whole number"),
            ({"n_per_round": True}, "n_per_round must be a whole number"),
            ({"n_simulations": 40.0}, "n_simulations must be a whole number"),
            ({"true_rates": {1: 0.6, "1": 0.3}}, "same label"),
        ],
    )
    def test_settings_that_ran_as_something_else_are_refused(self, kwargs, match):
        """Measured before the fix: rounds=1.9 ran one round; keys 1 and '1'
        simulated two groups and reported one of them twice."""
        args = {"true_rates": {"a": 0.4, "b": 0.3}, "n_simulations": 40, "rounds": 3}
        args.update(kwargs)
        with pytest.raises(ValueError, match=match):
            feedback_loop_simulation(**args)


# ---------------------------------------------------------------------------
# ExperimentAnalysis.spillover_detection
# ---------------------------------------------------------------------------


_PURE = ["P1", "P2", "P3", "P4"]
_MIXED = ["M1", "M2", "M3", "M4"]


def _spill_frames(absent, labelled=None):
    # Four pure-control and four mixed clusters: the test compares cluster means
    # (G2-09, 2026-12-01), and since G2-R3 it is a randomisation test over which
    # clusters are mixed, which needs more than 2 v 2 clusters (six assignments)
    # for any p-value to fall below 0.05.
    rng = np.random.default_rng(77)
    cl = [c for c in _PURE + _MIXED for _ in range(15)] + [
        labelled if labelled is not None else absent
    ] * 20
    y = list(rng.normal(0, 1, 120)) + list(rng.normal(5, 1, 20))
    ctl = pd.DataFrame({"g": ["f"] * 140, "cl": pd.Series(cl, dtype=object), "y": y})
    trt = pd.DataFrame(
        {"g": ["f"] * 60, "cl": [c for c in _MIXED for _ in range(15)], "y": rng.normal(0.5, 1, 60)}
    )
    return ctl, trt


def _cluster_p(frame, pure, mixed):
    """The cluster randomisation test, recomputed by enumeration."""
    from tests.test_fix_g2r3_stats_experiments import cluster_values, reference_p

    m, s = cluster_values([frame.y[frame.cl == i].to_numpy(float) for i in pure + mixed])
    return reference_p(m, s, [False] * len(pure) + [True] * len(mixed))


def _spillover(ctl, trt):
    exp = FairnessExperiment(
        ctl, trt, ["g"], "y", config=ExperimentConfig(n_bootstrap=50, random_state=1)
    )
    _quiet(exp.run_full_analysis)
    return _caught(ExperimentAnalysis(exp._result, experiment=exp).spillover_detection, "cl")


class TestSpilloverAbsentClusterIds:
    @pytest.mark.parametrize("absent", [np.nan, None, pd.NA, "", "None", "   ", "nan"], ids=repr)
    def test_an_absent_cluster_id_takes_no_part_whatever_its_spelling(self, absent):
        """Measured before the fix: '' and 'None' gave spillover_detected True,
        p 2.4e-05, n_pure_clusters 2 and n_pure_control_obs 50, while the
        warning said those 20 rows took no part; NaN gave p 0.516822."""
        ctl, trt = _spill_frames(absent)
        out, msgs = _spillover(ctl, trt)
        assert out["n_rows_missing_cluster_id"] == 20
        assert out["n_pure_clusters"] == 4 and out["n_pure_control_obs"] == 60
        assert out["n_mixed_control_obs"] == 60
        # Recomputed: the pure-control cluster means against the mixed clusters'
        # control means (between clusters since G2-09; a randomisation test over
        # which clusters are mixed since G2-R3).
        p = _cluster_p(ctl, _PURE, _MIXED)
        assert out["p_value"] == pytest.approx(p, abs=1e-6)
        assert out["spillover_detected"] is bool(p < 0.05)
        assert out["n_assignments"] == 70
        assert any("20 of 200 row(s) carry NO 'cl' value" in m for m in msgs)

    def test_control_the_same_rows_with_a_real_cluster_id_are_counted(self):
        ctl, trt = _spill_frames(None, labelled="Q")
        out, _ = _spillover(ctl, trt)
        assert out["n_rows_missing_cluster_id"] == 0
        assert out["n_pure_clusters"] == 5 and out["n_pure_control_obs"] == 80
        # The labelled rows take part: their cluster is the fifth pure mean.
        p = _cluster_p(ctl, _PURE + ["Q"], _MIXED)
        assert out["p_value"] == pytest.approx(p, abs=1e-6)
        assert out["n_assignments"] == 126

    def test_a_degenerate_variance_is_no_verdict(self):
        """The S15c guard had no pin: constant outcomes on both sides give scipy
        NaN, and `nan < 0.05` is False. Since G2-R3 the cluster randomisation
        test names it: the cluster values do not vary."""
        cl = [c for c in _PURE + _MIXED for _ in range(5)]
        ctl = pd.DataFrame({"g": ["f"] * 40, "cl": cl, "y": [1.0] * 40})
        trt = pd.DataFrame(
            {"g": ["f"] * 20, "cl": [c for c in _MIXED for _ in range(5)], "y": [1.0] * 20}
        )
        out, msgs = _spillover(ctl, trt)
        assert out["spillover_detected"] is None
        assert math.isnan(out["p_value"])
        assert "do not vary" in out["note"]
        json.dumps({k: v for k, v in out.items() if k != "p_value"}, allow_nan=False)


# ---------------------------------------------------------------------------
# FairnessExperiment.detect_heterogeneous_effects / run_full_analysis
# ---------------------------------------------------------------------------


def _shifted(seed, shifts=None, x_rows=1):
    shifts = shifts or {"f": 0.5, "m": 0.5}
    rng = np.random.default_rng(seed)
    arms = []
    for arm in (0, 1):
        g, y = [], []
        for grp, shift in shifts.items():
            g += [grp] * 60
            y += list(rng.normal(shift * arm, 1, 60))
        if x_rows:
            g += ["x"] * x_rows
            y += list(rng.normal(0.5 * arm, 1, x_rows))
        arms.append(pd.DataFrame({"g": g, "y": y}))
    return arms


def _run(c, t, n_bootstrap=100):
    exp = FairnessExperiment(
        c,
        t,
        ["g"],
        "y",
        config=ExperimentConfig(min_group_size=1, n_bootstrap=n_bootstrap, random_state=1),
    )
    return _caught(exp.run_full_analysis)


class TestHeterogeneityFromOneRowArms:
    def test_a_one_row_per_arm_intersection_does_not_decide_heterogeneity(self):
        """Measured before the fix: f and m at 60 rows per arm plus x at 1 row
        per arm, one true shift 0.5 for all: heterogeneity_detected True in 39 of
        40 seeds (1 of 40 without x), seed 0 at p 4.4e-12, and x's 95% interval
        [-0.633, -0.633]. After it, 1 of 40 with x as without it."""
        detected = []
        for seed in range(8):
            c, t = _shifted(seed)
            res, msgs = _run(c, t)
            detected.append(res.heterogeneity_detected)
            x = next(e for e in res.intersection_effects if e.intersection == ("x",))
            # Recomputed: the effect is still listed, from its two rows.
            assert x.effect == pytest.approx(
                float(t.y[t.g == "x"].iloc[0] - c.y[c.g == "x"].iloc[0]), abs=1e-12
            )
            assert math.isnan(x.ci_lower) and math.isnan(x.ci_upper)
            assert res.metadata["intersections_without_standard_error"] == 1
            assert any("arm of a single row" in m and "('x',)" in m for m in msgs)
            assert res.heterogeneity_detected in (True, False)
        assert detected.count(True) <= 1, detected

    def test_control_real_heterogeneity_beside_a_one_row_intersection_is_found(self):
        c, t = _shifted(0, shifts={"f": 0.0, "m": 2.0})
        res, _ = _run(c, t)
        assert res.heterogeneity_detected is True
        assert res.heterogeneity_p_value < 1e-6

    def test_two_estimable_intersections_are_needed(self):
        c, t = _shifted(1, shifts={"f": 0.5})
        res, msgs = _run(c, t)
        assert res.heterogeneity_detected is None
        assert math.isnan(res.heterogeneity_p_value)
        assert any("which then could not be computed" in m for m in msgs)

    def test_control_constant_arms_of_two_rows_are_still_an_exact_effect(self):
        c, t = _shifted(2)
        c = pd.concat([c, pd.DataFrame({"g": ["k", "k"], "y": [1.0, 1.0]})], ignore_index=True)
        t = pd.concat([t, pd.DataFrame({"g": ["k", "k"], "y": [1.0, 1.0]})], ignore_index=True)
        res, _ = _run(c, t)
        k = next(e for e in res.intersection_effects if e.intersection == ("k",))
        assert k.effect == pytest.approx(0.0, abs=1e-12)
        assert k.ci_lower == pytest.approx(0.0, abs=1e-12)
        assert res.metadata["intersections_without_standard_error"] == 1


# ---------------------------------------------------------------------------
# pulse.causal_skeleton.domain_dag_template
# ---------------------------------------------------------------------------


def _dag_frame(zip_tied_to="race", seed=3, n=600):
    rng = np.random.default_rng(seed)
    sex = rng.choice(["m", "f"], n)
    race = rng.choice(["w", "b"], n)
    driver = race if zip_tied_to == "race" else np.where(sex == "m", "w", "b")
    zip_ = np.where(
        driver == "w",
        rng.choice(["10001", "10002"], n, p=[0.9, 0.1]),
        rng.choice(["10001", "10002"], n, p=[0.1, 0.9]),
    )
    yrs = rng.integers(0, 20, n)
    return pd.DataFrame(
        {
            "sex": sex,
            "race": race,
            "zip_code": zip_,
            "postcode": rng.choice(["N", "S", "E", "W"], n),
            "years_experience": yrs,
            "hired": (yrs > 8).astype(int),
        }
    )


def _template(df):
    from vfairness.evaluation.vfairness_metrics.discovery import classify_column_roles
    from vfairness.operations.pulse.causal_skeleton import domain_dag_template

    roles = _quiet(
        classify_column_roles, df, declared_protected=["sex", "race"], declared_prediction="hired"
    )
    return roles, domain_dag_template("hiring", roles)


class TestDomainDagTemplateStatesOnlyMeasuredLinks:
    def test_a_zip_tied_to_race_is_not_said_to_encode_sex(self):
        """Measured before the fix: 'sex -> zip_code | sex is encoded in zip_code.'
        and 'sex -> postcode | sex is encoded in postcode.' for a zip tied to race
        alone and a postcode flagged by its name alone."""
        roles, t = _template(_dag_frame("race"))
        assert t["available"] is True
        indirect = [e for e in t["edges"] if e["kind"] == "indirect"]
        assert [(e["source"], e["target"]) for e in indirect] == [("race", "zip_code")]
        zip_role = next(r for r in roles["roles"] if r["column"] == "zip_code")
        assert indirect[0]["measured"] is True
        assert indirect[0]["association"] == pytest.approx(zip_role["evidence"]["correlation"])
        assert zip_role["evidence"]["protected_attribute"] == "race"
        assert all("encoded" not in e["reading"] for e in t["edges"])
        assert not any(
            e["source"] == "sex" and e["target"] in ("zip_code", "postcode") for e in t["edges"]
        )
        postcode = next(e for e in t["edges"] if e["source"] == "postcode")
        assert postcode["measured"] is False and "hypothesis, not measured" in postcode["reading"]

    def test_control_a_zip_tied_to_sex_is_linked_to_sex(self):
        _roles, t = _template(_dag_frame("sex"))
        indirect = [(e["source"], e["target"]) for e in t["edges"] if e["kind"] == "indirect"]
        assert indirect == [("sex", "zip_code")]

    def test_buckets_without_role_evidence_draw_no_link(self):
        from vfairness.operations.pulse.causal_skeleton import domain_dag_template

        t = domain_dag_template(
            "hiring",
            {"protected": ["sex"], "proxy_candidates": ["zip"], "job_relevant": ["years"]},
        )
        assert t["available"] is True
        assert not [e for e in t["edges"] if e["kind"] == "indirect"]
        assert next(e for e in t["edges"] if e["kind"] == "proxy")["measured"] is False


# ---------------------------------------------------------------------------
# pulse.scoring.score_model_over_frame
# ---------------------------------------------------------------------------


def _scoring_frame(label_name, n=200, seed=1):
    rng = np.random.default_rng(seed)
    sex = np.array(["m", "f"] * (n // 2))
    return pd.DataFrame(
        {
            "sex": sex,
            "age": rng.integers(20, 70, n),
            label_name: np.where(sex == "m", rng.binomial(1, 0.8, n), rng.binomial(1, 0.2, n)),
        }
    )


class TestScoringReadsGroundTruthAsGroundTruth:
    @pytest.mark.parametrize("label_name", ["outcome", "label", "target", "Outcome", " target "])
    def test_a_ground_truth_label_is_not_a_decision(self, label_name):
        """Measured before the fix: a frame with sex, age and outcome never
        called the model ('Dataset already carries a named decision column'),
        and run_pulse then refused it."""
        from vfairness.operations.pulse import orchestrator as O
        from vfairness.operations.pulse.scoring import score_model_over_frame

        df = _scoring_frame(label_name)
        seen = []

        def build(payload, cols):
            seen.append(list(cols))
            return (lambda X: (np.asarray(X)[:, 0] > 45).astype(float)), "upload"

        out, feats, notes, _deg = _quiet(
            score_model_over_frame,
            df.copy(),
            {"protected_attributes": ["sex"]},
            {"model_base64": "x"},
            build,
        )
        assert seen == [["age"]]
        assert feats == ["age"]
        assert "prediction" in out.columns
        # Recomputed: the model's rule over the age column.
        assert out["prediction"].tolist() == (df["age"] > 45).astype(float).tolist()
        assert any(n.startswith("Scored uploaded model over 200 rows") for n in notes)
        if label_name.strip().lower() == label_name:
            assert O._pick(out, O._PREDICTION_LIKE_NAMES) == "prediction"
            assert O._pick(out, O._LABEL_NAMES) == label_name

    def test_control_a_named_decision_column_is_kept_and_not_rescored(self):
        from vfairness.operations.pulse.scoring import score_model_over_frame

        df = _scoring_frame("outcome")
        df["decision"] = 1
        called = []
        out, _feats, notes, _deg = _quiet(
            score_model_over_frame,
            df.copy(),
            {"protected_attributes": ["sex"]},
            {"model_base64": "x"},
            lambda p, c: called.append(1),
        )
        assert called == [] and "prediction" not in out.columns
        assert any("named decision column" in n for n in notes)

    def test_an_all_missing_feature_says_it_was_filled_with_zero(self):
        from vfairness.operations.pulse.scoring import score_model_over_frame

        df = _scoring_frame("y_true")
        df["empty"] = np.nan
        df["half"] = np.where(np.arange(200) % 2 == 0, np.nan, 3.0)
        out, _f, notes, deg = _quiet(
            score_model_over_frame,
            df,
            {"protected_attributes": ["sex"]},
            {"model_base64": "x"},
            lambda p, c: ((lambda X: np.zeros(len(X))), "upload"),
        )
        text = " ".join(notes) + " ".join(d["detail"] for d in deg)
        assert "'empty' (200 value(s) filled with 0, because the column holds no value)" in text
        assert "'half' (100 value(s) filled with the column median)" in text


# ---------------------------------------------------------------------------
# preprocessing.bias_detection.proxy: _measure_link and its callers
# ---------------------------------------------------------------------------


def _proxy_frame(n_bad, fill, n=400, seed=0):
    rng = np.random.default_rng(seed)
    race = rng.choice(["w", "b"], n)
    b = (race == "b") * 1.0 + rng.normal(0, 0.3, n)
    a = b + rng.normal(0, 0.1, n)
    a[:n_bad] = fill
    return pd.DataFrame({"A": a, "B": b, "race": race})


class TestProxyLinksOnInfiniteCells:
    @pytest.mark.parametrize("fill", [np.inf, -np.inf])
    def test_infinite_cells_do_not_pass_the_row_floor(self, fill):
        """Measured before the fix: 389 of 400 A cells inf gave (0.7226, None),
        measured from 11 finite rows; the same rows as NaN were refused."""
        from vfairness.preprocessing.bias_detection.proxy import _measure_link

        df = _proxy_frame(389, fill)
        value, why = _measure_link(df["A"], df["race"])
        assert value is None
        assert "only 11 aligned non-null row(s), the link needs 30" in why
        assert "389 row(s) holding an infinite value were left out" in why
        nan_value, nan_why = _measure_link(_proxy_frame(389, np.nan)["A"], df["race"])
        assert nan_value is None and nan_why.startswith("only 11 aligned")

    def test_control_enough_finite_rows_are_measured_on_those_rows(self):
        from vfairness.evaluation.vfairness_metrics.discovery import association_strength
        from vfairness.preprocessing.bias_detection.proxy import _measure_link

        df = _proxy_frame(50, np.inf)
        value, why = _measure_link(df["A"], df["race"])
        finite = df.iloc[50:]
        assert why is None
        assert value == pytest.approx(association_strength(finite["A"], finite["race"]), rel=1e-12)
        assert value > 0.5

    def test_the_chain_search_and_the_mcp_tool_read_incomplete(self):
        from vfairness.mcp.tools import detect_proxies
        from vfairness.preprocessing.bias_detection.proxy import find_proxy_chains

        df = _proxy_frame(389, np.inf)
        r = _quiet(find_proxy_chains, df, "race", n_permutations=0)
        assert ("A", "race") in [(a, b) for a, b, _why in r.pairs_not_computed]
        out = _quiet(detect_proxies, df, ["race"])
        assert out["summary"].startswith("Proxy analysis INCOMPLETE")
        assert out["coverage"]["chains_are_a_measurement"] is False

    def test_a_link_whose_measurement_raises_is_recorded_not_dropped(self, monkeypatch):
        """The except branch around each link had no pin: dropping the record
        left a search that raised looking like one that found nothing."""
        import vfairness
        from vfairness.preprocessing.bias_detection import proxy

        real = proxy._measure_link

        def flaky(a, b):
            if a.name == "B":
                raise RuntimeError("boom")
            return real(a, b)

        monkeypatch.setattr(proxy, "_measure_link", flaky)
        r = _quiet(proxy.find_proxy_chains, _proxy_frame(0, 0.0), "race", n_permutations=0)
        assert ("B", "race", "RuntimeError: boom") in r.pairs_not_computed
        public = _quiet(vfairness.find_proxy_chains, _proxy_frame(0, 0.0), "race", n_permutations=0)
        assert public.complete is False
        # CONTROL: without the fault the same frame is searched completely.
        monkeypatch.setattr(proxy, "_measure_link", real)
        ok = _quiet(vfairness.find_proxy_chains, _proxy_frame(0, 0.0), "race", n_permutations=0)
        assert ok.pairs_not_computed == [] and ok.complete is True

    def test_the_mcp_tool_reads_a_search_that_raised_as_incomplete(self, monkeypatch):
        """detect_proxies' except branch: 'complete' None turned True stayed green."""
        import vfairness
        from vfairness.mcp.tools import detect_proxies

        df = _proxy_frame(0, 0.0)
        ok = _quiet(detect_proxies, df, ["race"])
        assert ok["summary"].startswith("Proxy analysis complete")

        def broken(*a, **k):
            raise RuntimeError("search fell over")

        monkeypatch.setattr(vfairness, "find_proxy_chains", broken)
        out = _quiet(detect_proxies, df, ["race"])
        assert out["summary"].startswith("Proxy analysis INCOMPLETE")
        assert out["proxy_chain_coverage"]["race"]["complete"] is None
        assert "COULD NOT CHECK" in out["proxy_chain_coverage"]["race"]["coverage_note"]
        assert out["coverage"]["chains_are_a_measurement"] is False


# ---------------------------------------------------------------------------
# causal.mediate.decompose_mediation: a graph without the path
# ---------------------------------------------------------------------------


def _gml(nodes, edges):
    parts = ["graph [", "  directed 1"]
    idx = {n: i for i, n in enumerate(nodes)}
    parts += [f'  node [ id {i} label "{n}" ]' for n, i in idx.items()]
    parts += [f"  edge [ source {idx[a]} target {idx[b]} ]" for a, b in edges]
    return "\n".join(parts + ["]"])


class TestMediationWithoutAPath:
    def _data(self):
        rng = np.random.default_rng(1)
        n = 300
        race = rng.integers(0, 2, n)
        edu = race * 1.0 + rng.normal(0, 1, n)
        hired = 1.5 * race + 0.8 * edu + rng.normal(0, 1, n)
        return pd.DataFrame({"race": race, "education": edu, "hired": hired})

    def test_no_path_is_answered_as_such_never_as_a_measured_zero(self):
        """Measured before the fix: raw gap 2.53, total_effect 0.0, natural
        direct 1.786 and natural indirect -1.786."""
        pytest.importorskip("dowhy")
        from vfairness.operations.causal.mediate import decompose_mediation

        nodes = ["race", "education", "hired"]
        res = _quiet(
            decompose_mediation,
            _gml(nodes, [("race", "education")]),
            self._data(),
            ["race"],
            ["hired"],
            ["education"],
        )
        (dec,) = res.decompositions
        assert dec.total_effect is None and dec.natural_direct_effect is None
        assert dec.natural_indirect_effect is None and dec.proportion_mediated is None
        assert any("no directed path from 'race' to 'hired'" in n for n in dec.notes)
        assert any("no directed path" in w for w in res.warnings)
        json.dumps(res.to_dict(), allow_nan=False)

    def test_control_with_the_path_the_total_is_the_raw_gap(self):
        pytest.importorskip("dowhy")
        from vfairness.operations.causal.mediate import decompose_mediation

        df = self._data()
        nodes = ["race", "education", "hired"]
        gml = _gml(nodes, [("race", "education"), ("education", "hired"), ("race", "hired")])
        (dec,) = _quiet(
            decompose_mediation, gml, df, ["race"], ["hired"], ["education"]
        ).decompositions
        gap = float(df.hired[df.race == 1].mean() - df.hired[df.race == 0].mean())
        assert dec.total_effect == pytest.approx(gap, rel=1e-6)
        assert dec.natural_indirect_effect == pytest.approx(
            dec.total_effect - dec.natural_direct_effect, abs=1e-9
        )


# ---------------------------------------------------------------------------
# net.egress
# ---------------------------------------------------------------------------

_PUBLIC_IP = "93.184.216.34"
_OTHER_IP = "93.184.216.35"
_LONG_OK = "a" * 63 + ".example"


def _write_certs(tmp_path):
    """A throwaway CA and a certificate for front.example signed by it (the
    extensions Python 3.13's strict verification asks for)."""
    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "r06 test CA")])
    usage = x509.KeyUsage(
        digital_signature=True,
        content_commitment=False,
        key_encipherment=False,
        data_encipherment=False,
        key_agreement=False,
        key_cert_sign=True,
        crl_sign=True,
        encipher_only=False,
        decipher_only=False,
    )
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(usage, critical=True)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )
    key = ec.generate_private_key(ec.SECP256R1())
    cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "front.example")]))
        .issuer_name(ca_name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("front.example")]), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    paths = [tmp_path / "ca.pem", tmp_path / "cert.pem", tmp_path / "key.pem"]
    paths[0].write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    paths[1].write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    paths[2].write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return [str(p) for p in paths]


@pytest.fixture
def stub(monkeypatch):
    """Loopback servers the guard sees as public hosts.

    ``state["routes"][(host, path)]`` is ``(status, headers)``; anything else
    answers 200 with a small JSON body. Every request is recorded with its host
    and path, and every dial records the address the adapter asked for before
    it is sent to loopback. ``state["add_tls"](tmp_path)`` adds an https server.
    """
    state: dict = {"routes": {}, "hits": [], "dialled": []}
    servers = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def _serve(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            state["hits"].append((host, self.path))
            status, headers = state["routes"].get((host, self.path), (200, {}))
            body = b"" if status != 200 else b'{"ok": true}'
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _serve  # noqa: N815
        do_POST = _serve  # noqa: N815

        def log_message(self, *args):
            pass

    def start(server):
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server.server_address[1]

    state["port"] = start(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler))

    def add_tls(tmp_path):
        ca, cert, key = _write_certs(tmp_path)
        tls = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(cert, key)
        tls.socket = ctx.wrap_socket(tls.socket, server_side=True)
        state["tls_port"] = start(tls)
        state["ca"] = ca

    state["add_tls"] = add_tls
    table = {"front.example": _PUBLIC_IP, "other.example": _OTHER_IP, _LONG_OK: _PUBLIC_IP}
    real_gai, real_cc = socket.getaddrinfo, u3conn.create_connection

    def fake_gai(host, port, *args, **kwargs):
        if host in table:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (table[host], port))
            ]
        if host in ("127.0.0.1", "::1", "localhost"):
            return real_gai(host, port, *args, **kwargs)
        # Encoded as the real resolver does, so an IDNA-invalid name fails as it
        # would; anything else is never looked up.
        host.encode("idna")
        raise socket.gaierror(f"test resolver: {host} is not answered")

    def fake_cc(address, *args, **kwargs):
        state["dialled"].append(str(address[0]).strip("[]"))
        return real_cc(("127.0.0.1", address[1]), *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_gai)
    monkeypatch.setattr(u3conn, "create_connection", fake_cc)
    try:
        yield state
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


class TestEgressPins:
    def test_allow_http_reaches_every_hop_so_a_downgrade_is_refused(self, stub, tmp_path):
        """GP8 (the session always allow_http=True) stayed green: an https to
        http redirect would have been followed with allow_http False."""
        stub["add_tls"](tmp_path)
        port, tls = stub["port"], stub["tls_port"]
        stub["routes"][("front.example", "/down")] = (
            302,
            {"Location": f"http://other.example:{port}/plain"},
        )
        url = f"https://front.example:{tls}/down"
        with pytest.raises(RedirectRefusedError, match="scheme 'http' not allowed"):
            guarded_post(url, verify=stub["ca"], json={}, timeout=5)
        assert stub["hits"] == [("front.example", "/down")]
        # CONTROL: allowed, the same chain is followed to the plain-http hop.
        stub["hits"].clear()
        ok = guarded_post(url, allow_http=True, verify=stub["ca"], json={}, timeout=5)
        assert ok.status_code == 200
        assert stub["hits"] == [("front.example", "/down"), ("other.example", "/plain")]

    def test_allow_loopback_reaches_the_session(self, stub):
        """GP6 (allow_loopback not passed to the session) stayed green on every
        net and LLM test file: it would refuse every local judge."""
        port = stub["port"]
        ok = guarded_post(
            f"http://127.0.0.1:{port}/local",
            allow_http=True,
            allow_loopback=True,
            json={},
            timeout=5,
        )
        assert ok.status_code == 200 and stub["hits"] == [("127.0.0.1", "/local")]
        stub["routes"][("front.example", "/hop")] = (
            302,
            {"Location": f"http://127.0.0.1:{port}/after"},
        )
        hop = guarded_post(
            f"http://front.example:{port}/hop",
            allow_http=True,
            allow_loopback=True,
            json={},
            timeout=5,
        )
        assert hop.status_code == 200 and stub["hits"][-1] == ("127.0.0.1", "/after")
        # CONTROL: without the opt-in both are refused, the redirect at its hop.
        stub["hits"].clear()
        with pytest.raises(SSRFError):
            guarded_post(f"http://127.0.0.1:{port}/local", allow_http=True, json={}, timeout=5)
        assert stub["hits"] == []
        with pytest.raises(RedirectRefusedError):
            guarded_post(f"http://front.example:{port}/hop", allow_http=True, json={}, timeout=5)
        assert stub["hits"] == [("front.example", "/hop")]

    def test_guarded_post_closes_its_session_on_success_and_on_refusal(self, stub, monkeypatch):
        """GP5 (the session never closed) stayed green."""
        closed = []
        real_close = GuardedSession.close

        def counting(self):
            closed.append(self)
            real_close(self)

        monkeypatch.setattr(GuardedSession, "close", counting)
        port = stub["port"]
        guarded_post(f"http://front.example:{port}/x", allow_http=True, json={}, timeout=5)
        assert len(closed) == 1
        stub["routes"][("front.example", "/meta")] = (
            302,
            {"Location": "http://169.254.169.254/latest/"},
        )
        with pytest.raises(RedirectRefusedError):
            guarded_post(f"http://front.example:{port}/meta", allow_http=True, json={}, timeout=5)
        assert len(closed) == 2 and closed[0] is not closed[1]
        assert closed[1]._guard_adapters == {}

    def test_a_pinned_adapter_refuses_a_host_it_was_not_pinned_to(self, stub):
        """PA2 (the host check accepting any host) stayed green: the foreign host
        would then have been dialled at the vetted address."""
        port = stub["port"]
        adapter = PinnedIPAdapter("front.example", _PUBLIC_IP, tls=False)
        foreign = requests.Request("POST", f"http://other.example:{port}/x", json={}).prepare()
        with pytest.raises(
            SSRFError, match="pinned to 'front.example' was asked to send to 'other.example'"
        ):
            adapter.send(foreign, timeout=5)
        with pytest.raises(SSRFError):
            adapter.build_connection_pool_key_attributes(foreign, True)
        with pytest.raises(SSRFError):
            adapter.get_connection(foreign.url)
        assert stub["dialled"] == [] and stub["hits"] == []
        # CONTROL: its own host is sent, at the vetted address.
        own = requests.Request("POST", f"http://front.example:{port}/x", json={}).prepare()
        assert adapter.send(own, timeout=5).status_code == 200
        assert stub["dialled"] == [_PUBLIC_IP]
        adapter.close()

    def test_a_refused_redirect_names_the_hop_whose_location_was_refused(self, stub):
        """GS8 (the refusal naming the first origin) stayed green on 420 tests."""
        port = stub["port"]
        stub["routes"][("front.example", "/a")] = (
            302,
            {"Location": f"http://other.example:{port}/b"},
        )
        stub["routes"][("other.example", "/b")] = (302, {"Location": "http://169.254.169.254/x"})
        with pytest.raises(RedirectRefusedError) as refused:
            guarded_post(f"http://front.example:{port}/a", allow_http=True, json={}, timeout=5)
        msg = str(refused.value)
        assert f"a redirect from http://other.example:{port} was not followed" in msg
        assert "front.example" not in msg
        assert stub["hits"] == [("front.example", "/a"), ("other.example", "/b")]
        # CONTROL: a one-hop refusal names the first origin, which is the last hop.
        stub["routes"][("front.example", "/a")] = (302, {"Location": "http://169.254.169.254/x"})
        with pytest.raises(RedirectRefusedError, match=f"from http://front.example:{port} "):
            guarded_post(f"http://front.example:{port}/a", allow_http=True, json={}, timeout=5)


_IDNA_INVALID = [
    "http://" + "a" * 64 + ".example/",
    "http://.。/",
    "https://a..b.example/",
]


class TestIdnaInvalidHostnames:
    @pytest.mark.parametrize("url", _IDNA_INVALID)
    def test_an_idna_invalid_hostname_is_an_ssrf_error(self, stub, url):
        """Measured before the fix: UnicodeError('label empty or too long'),
        which callers catching SSRFError (validity's endpoint check) did not catch."""
        with pytest.raises(SSRFError, match="not a valid hostname"):
            validate_endpoint(url, allow_http=True)
        with pytest.raises(SSRFError):
            GuardedSession(allow_http=True).get_adapter(url)
        # CONTROL: a 63-character label is a hostname.
        assert validate_endpoint(f"http://{_LONG_OK}/", allow_http=True)[2] == [_PUBLIC_IP]

    # Header values are latin-1 on the wire, so the stub can send only ASCII names.
    @pytest.mark.parametrize("location", [_IDNA_INVALID[0], "http://a..b.example/"])
    def test_a_redirect_to_one_is_a_redirect_refusal(self, stub, location):
        port = stub["port"]
        stub["routes"][("front.example", "/r")] = (302, {"Location": location})
        with pytest.raises(RedirectRefusedError, match="not a valid hostname"):
            guarded_post(f"http://front.example:{port}/r", allow_http=True, json={}, timeout=5)
        assert stub["hits"] == [("front.example", "/r")]

    def test_the_wrapper_converts_a_unicode_error_raised_on_a_hop(self, stub, monkeypatch):
        """A UnicodeError from anywhere on a redirect hop reaches the caller as a
        redirect refusal, not past the wrapper."""
        port = stub["port"]
        stub["routes"][("front.example", "/r")] = (
            302,
            {"Location": f"http://other.example:{port}/z"},
        )
        real = E.validate_endpoint

        def raising(url, **kw):
            if "other.example" in url:
                raise UnicodeError("label empty or too long")
            return real(url, **kw)

        monkeypatch.setattr(E, "validate_endpoint", raising)
        with pytest.raises(RedirectRefusedError, match="label empty or too long"):
            guarded_post(f"http://front.example:{port}/r", allow_http=True, json={}, timeout=5)
