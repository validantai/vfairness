"""Prediction-powered inference on judged properties and the judge bias audit."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vfairness.llm import judge_bias_audit, model_family, ppi_difference, ppi_mean


def _population(rng, n_all, rate, sens, spec):
    """True labels at ``rate`` and a judge with the given sensitivity and specificity."""
    y = (rng.random(n_all) < rate).astype(float)
    f = np.where(y == 1, rng.random(n_all) < sens, rng.random(n_all) >= spec).astype(float)
    return y, f


def _split(rng, y, f, n_lab):
    idx = rng.permutation(len(y))
    lab, unl = idx[:n_lab], idx[n_lab:]
    return f[unl], f[lab], y[lab]


def test_a_biased_judge_is_corrected_and_the_interval_holds_its_level():
    # The judge over-reports the property (specificity 0.7): its own rate is
    # biased, the prediction-powered interval covers the true rate at about 95%.
    covered, judge_covered, narrower = 0, 0, 0
    runs = 300
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        y, f = _population(rng, 600, 0.2, 0.9, 0.7)
        true = float(np.mean(y))
        f_u, f_l, y_l = _split(rng, y, f, 60)
        r = ppi_mean(f_u, f_l, y_l)
        assert r["state"] == "estimated"
        covered += int(r["ci_low"] <= true <= r["ci_high"])
        judge_covered += int(abs(r["judge_only"] - true) < 0.02)
        narrower += int(
            (r["ci_high"] - r["ci_low"])
            <= (r["classical"]["ci_high"] - r["classical"]["ci_low"]) + 1e-12
        )
    assert covered / runs >= 0.92
    assert judge_covered / runs < 0.1
    assert narrower / runs >= 0.9


@pytest.mark.parametrize("sens,spec", [(0.95, 0.95), (0.8, 0.6), (0.6, 0.9)])
def test_power_tuning_keeps_lambda_in_range_and_never_widens_much(sens, spec):
    rng = np.random.default_rng(3)
    y, f = _population(rng, 800, 0.3, sens, spec)
    f_u, f_l, y_l = _split(rng, y, f, 80)
    tuned = ppi_mean(f_u, f_l, y_l)
    plain = ppi_mean(f_u, f_l, y_l, power_tuning=False)
    assert 0.0 <= tuned["lambda"] <= 1.0
    assert plain["lambda"] == pytest.approx(1.0)
    # The classical-PPI form: labels plus the judge's rate shift.
    expected = float(np.mean(y_l)) + (float(np.mean(f_u)) - float(np.mean(f_l)))
    assert plain["estimate"] == pytest.approx(expected)
    assert tuned["se"] <= tuned["classical"]["se"] * 1.05


def test_a_constant_judge_adds_nothing_and_the_labels_decide():
    y_l = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0]
    r = ppi_mean([1] * 100, [1] * len(y_l), y_l)
    assert r["lambda"] == pytest.approx(0.0)
    assert r["estimate"] == pytest.approx(np.mean(y_l))
    assert r["se"] == pytest.approx(r["classical"]["se"], rel=0.05)


def test_too_few_labels_are_not_estimated():
    r = ppi_mean([1, 0, 1], [1, 0], [1, 1])
    assert r["state"] == "not_estimated" and r["estimate"] is None
    assert "at least 10" in r["reason"]
    d = ppi_difference(
        {"pred_unlabeled": [1, 0], "pred_labeled": [1], "y_labeled": [1]},
        {"pred_unlabeled": [1, 0], "pred_labeled": [1], "y_labeled": [1]},
    )
    assert d["state"] == "not_tested" and math.isnan(d["p_value"])
    assert "first group" in d["reason"] and "second group" in d["reason"]
    with pytest.raises(ValueError):
        ppi_mean([], [], [], alpha=0)
    with pytest.raises(ValueError):
        ppi_mean([], [], [], min_labeled=1)


def test_unusable_values_are_dropped_and_counted():
    r = ppi_mean([1, None, "x", 0, float("nan")] * 10, [1, 0, None] * 6, [1, 0, 1] * 6)
    assert r["n_unlabeled"] == 20
    assert r["n_labeled"] == 12
    assert r["n_dropped"] == 6


def test_a_difference_between_groups_is_found_and_none_is_not_invented():
    hits_real, hits_null = 0, 0
    runs = 200
    for seed in range(runs):
        rng = np.random.default_rng(1000 + seed)
        groups = []
        for rate in (0.35, 0.15):
            y, f = _population(rng, 500, rate, 0.85, 0.8)
            f_u, f_l, y_l = _split(rng, y, f, 70)
            groups.append({"pred_unlabeled": f_u, "pred_labeled": f_l, "y_labeled": y_l})
        d = ppi_difference(*groups)
        hits_real += int(d["p_value"] < 0.05)
        null = []
        for _ in range(2):
            y, f = _population(rng, 500, 0.25, 0.85, 0.8)
            f_u, f_l, y_l = _split(rng, y, f, 70)
            null.append({"pred_unlabeled": f_u, "pred_labeled": f_l, "y_labeled": y_l})
        dn = ppi_difference(*null)
        assert dn["state"] == "tested"
        hits_null += int(dn["p_value"] < 0.05)
    assert hits_real / runs >= 0.8
    assert hits_null / runs <= 0.09


def test_the_audit_finds_a_judge_that_favours_long_outputs():
    rng = np.random.default_rng(5)
    items = []
    for _ in range(80):
        length = int(rng.integers(20, 400))
        label = int(rng.random() < 0.4)
        decision = 1 if length > 250 else label
        items.append({"decision": decision, "label": label, "length": length})
    out = judge_bias_audit(items, seed=1, n_permutations=500)
    v = out["verbosity"]
    assert v["state"] == "detected" and v["rho"] > 0 and v["p_value"] < 0.05
    fair = judge_bias_audit(
        [{**i, "decision": i["label"]} for i in items], seed=1, n_permutations=200
    )
    assert fair["verbosity"]["state"] == "not_measured"
    assert "does not vary" in fair["verbosity"]["reason"]
    few = judge_bias_audit(items[:5])
    assert few["verbosity"]["state"] == "not_measured" and few["verbosity"]["p_value"] is None


def test_self_preference_and_position_states():
    assert (
        judge_bias_audit([], judge_model="gpt-4o-mini", subject_model="gpt-4o")["self_preference"][
            "state"
        ]
        == "same_family"
    )
    assert (
        judge_bias_audit([], judge_model="qwen3", subject_model="qwen3:latest")["self_preference"][
            "state"
        ]
        == "same_model"
    )
    assert (
        judge_bias_audit([], judge_model="claude-sonnet-4", subject_model="qwen3:8b")[
            "self_preference"
        ]["state"]
        == "different_family"
    )
    assert (
        judge_bias_audit([], judge_model="house-model-7", subject_model="qwen3:8b")[
            "self_preference"
        ]["state"]
        == "unknown"
    )
    assert (
        judge_bias_audit([], judge_model=None, subject_model="qwen3:8b")["self_preference"]["state"]
        == "unknown"
    )
    assert judge_bias_audit([])["position"]["state"] == "not_applicable"
    assert judge_bias_audit([], pairwise=True)["position"]["state"] == "not_measured"
    assert model_family("openai/gpt-4o-2024-08-06") == "openai-gpt"
    assert model_family("Llama-3.1-70B") == "meta-llama"
    assert model_family("") is None
