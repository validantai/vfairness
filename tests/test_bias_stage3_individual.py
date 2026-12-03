"""G-30: the individual-level readings are one public module, shared by Pulse
and the bias detector.

Before this change the neighbour consistency, the Theil decomposition and the
counterfactual flip existed only inside Pulse (``_individual_fairness`` in the
orchestrator, ``_counterfactual_flip_pass`` in the scoring module), so a bias
audit could not produce them and nothing kept the two readings the same.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics.individual import (
    NO_FAVOURABLE_OUTCOMES,
    NO_SIMILARITY_FEATURES,
    NOT_A_MODEL_INPUT,
    NOTHING_SCANNABLE,
    TOO_FEW_ROWS,
    counterfactual_flip,
    knn_consistency,
    similarity_columns,
    theil_decomposition,
)
from vfairness.operations.pulse import run_pulse
from vfairness.preprocessing.bias_detection import BiasDetector


def _frame(n: int, noise: float, seed: int) -> pd.DataFrame:
    """Decision fixed by the features, then B's decisions re-drawn with prob ``noise``."""
    rng = np.random.default_rng(seed)
    g = np.where(np.arange(n) % 2 == 0, "A", "B").astype(object)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    d = (x1 + x2 > 0).astype(int)
    redraw = (g == "B") & (rng.random(n) < noise)
    d = np.where(redraw, rng.integers(0, 2, n), d)
    return pd.DataFrame({"group": g, "x1": x1, "x2": x2, "decision": d})


# ── knn_consistency ──────────────────────────────────────────────────────


def test_arbitrary_treatment_of_one_group_lowers_its_consistency():
    clean = knn_consistency(
        _frame(1000, 0.0, 1), _frame(1000, 0.0, 1)["decision"], ["group"], exclude=["decision"]
    )
    df = _frame(1000, 0.6, 1)
    noisy = knn_consistency(df, df["decision"], ["group"], exclude=["decision"])
    assert clean["available"] and noisy["available"]
    assert clean["consistency"] > 0.85
    assert noisy["consistency"] < clean["consistency"] - 0.1
    pg = noisy["per_group"]["group"]
    assert pg["B"] < pg["A"] - 0.15
    assert noisy["features_used"] == ["x1", "x2"]
    assert noisy["k"] == 10 and noisy["n_evaluated"] == 1000 and not noisy["sampled"]


def test_consistency_on_a_line_matches_the_hand_count():
    # 120 points on a line, decisions in blocks of 10, k=2: each point's two
    # nearest neighbours are x-1 and x+1 (x+1, x+2 and x-1, x-2 at the ends),
    # so the 22 points at a block edge agree with one neighbour in two and
    # every other point with both: (98 + 22 * 0.5) / 120.
    x = np.arange(120, dtype=float)
    df = pd.DataFrame({"x": x, "group": np.where(x < 60, "A", "B")})
    # Declared: an undeclared 0, 1, 2, ... column is read as a row number and
    # kept out of the similarity space (R-02 re-audit, 2026-11-30).
    r = knn_consistency(df, (x // 10) % 2, ["group"], k=2, feature_columns=["x"])
    assert r["consistency"] == pytest.approx(109 / 120, abs=1e-12)
    # Group A holds 5 left edges (10..50) and 6 right edges (9..59): (49 + 5.5) / 60.
    assert r["per_group"]["group"]["A"] == pytest.approx(54.5 / 60, abs=1e-12)


def test_the_protected_and_excluded_columns_never_define_similarity():
    df = _frame(400, 0.0, 2)
    df["row_id_text"] = [f"id{i}" for i in range(len(df))]  # an identifier, not a category
    spec = similarity_columns(df, ["group", "decision"])
    assert [c for _k, c in spec] == ["x1", "x2"]
    only = similarity_columns(df, ["group", "decision"], feature_columns=["x2"])
    assert [c for _k, c in only] == ["x2"]
    # A decision column left in the space makes every row agree with its neighbours.
    leaky = knn_consistency(df, df["decision"], ["group"], feature_columns=["decision"])
    honest = knn_consistency(df, df["decision"], ["group"], exclude=["decision"])
    assert leaky["consistency"] > honest["consistency"]


def test_too_few_rows_and_no_feature_are_said_not_read_as_clean():
    small = _frame(60, 0.0, 3)
    r = knn_consistency(small, small["decision"], ["group"], exclude=["decision"])
    assert r["available"] is False and r["reason_code"] == TOO_FEW_ROWS
    assert "60" in r["reason"]
    df = _frame(300, 0.0, 3)[["group", "decision"]]
    r = knn_consistency(df, df["decision"], ["group"], exclude=["decision"])
    assert r["available"] is False and r["reason_code"] == NO_SIMILARITY_FEATURES


def test_a_large_frame_is_read_on_a_seeded_subsample():
    df = _frame(2500, 0.2, 4)
    a = knn_consistency(df, df["decision"], ["group"], exclude=["decision"], sample_cap=1000)
    b = knn_consistency(df, df["decision"], ["group"], exclude=["decision"], sample_cap=1000)
    assert a["sampled"] and a["n_evaluated"] == 1000
    assert a["consistency"] == pytest.approx(b["consistency"], abs=1e-12)


# ── theil_decomposition ──────────────────────────────────────────────────


def test_theil_between_share_follows_the_group_gap():
    n = 4000
    g = np.where(np.arange(n) % 2 == 0, "A", "B")
    df = pd.DataFrame({"group": g})
    # Half the rows favourable, the same half in each group.
    even = theil_decomposition(df, (np.arange(n) < n // 2).astype(int), ["group"])
    # A: 90% favourable, B: 10%.
    rng = np.random.default_rng(5)
    y = (rng.random(n) < np.where(g == "A", 0.9, 0.1)).astype(int)
    gap = theil_decomposition(df, y, ["group"])
    row = gap["per_attribute"][0]
    mu = y.mean()
    total = math.log(1 / mu)
    between = sum(
        (np.mean(g == k)) * (y[g == k].mean() / mu) * math.log(y[g == k].mean() / mu)
        for k in ("A", "B")
    )
    assert row["total"] == pytest.approx(total, rel=1e-9)
    assert row["between_groups"] == pytest.approx(between, rel=1e-9)
    assert row["within_groups"] == pytest.approx(total - between, rel=1e-9)
    assert row["between_share"] > 0.4
    assert even["per_attribute"][0]["between_share"] < 0.01
    assert gap["worst"]["attribute"] == "group"


def test_theil_with_no_favourable_outcome_is_not_a_measurement():
    df = pd.DataFrame({"group": ["A", "B"] * 50})
    r = theil_decomposition(df, [0] * 100, ["group"])
    assert r["available"] is False and r["reason_code"] == NO_FAVOURABLE_OUTCOMES
    assert r["worst"] is None


# ── counterfactual_flip ──────────────────────────────────────────────────


def _people(n: int = 200, seed: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "gender": ["A", "B"] * (n // 2),
            "region": rng.choice(["north", "south", "east"], n),
            "origin": rng.choice([f"c{i}" for i in range(8)], n),
            "income": rng.normal(50.0, 10.0, n),
        }
    )


def test_a_model_that_decides_on_the_attribute_flips_every_row():
    df = _people()
    r = counterfactual_flip(df, ["gender"], lambda f: (f["gender"] == "B").astype(float).to_numpy())
    (row,) = r["per_attribute"]
    assert r["available"] is True
    assert row["flip_rate"] == pytest.approx(1.0)
    assert row["score_scale"] == "binary"
    # One call for the base scores (none supplied) and one for the swap.
    assert r["model_calls_added"] == 2


def test_a_model_that_ignores_the_attribute_does_not_flip():
    df = _people()
    base = (df["income"] > 50).astype(float).to_numpy()
    r = counterfactual_flip(
        df,
        ["gender", "region"],
        lambda f: (f["income"] > 50).astype(float).to_numpy(),
        base_scores=base,
    )
    rates = {e["attribute"]: e["flip_rate"] for e in r["per_attribute"]}
    assert rates == {"gender": 0.0, "region": 0.0}
    region = next(e for e in r["per_attribute"] if e["attribute"] == "region")
    assert region["model_calls"] == 3


def test_probability_scores_are_read_at_the_threshold_and_raw_scores_only_by_size():
    df = _people()

    def prob(f):
        z = (f["income"].to_numpy() - 50) / 10 + 0.8 * (f["gender"] == "B").to_numpy()
        return 1 / (1 + np.exp(-z))

    p = counterfactual_flip(df, ["gender"], prob)["per_attribute"][0]
    assert p["score_scale"] == "probability" and p["threshold"] == 0.5
    assert 0.0 < p["flip_rate"] < 1.0
    raw = counterfactual_flip(
        df,
        ["gender", "region"],
        lambda f: f["income"].to_numpy() * 2 + 3 * (f["gender"] == "B").to_numpy(),
    )
    g = raw["per_attribute"][0]
    assert g["flip_rate"] is None and g["mean_abs_delta"] == pytest.approx(3.0)
    assert raw["skipped"][0]["attribute"] == "region"
    assert "unbounded raw scores" in raw["skipped"][0]["reason"]


def test_attributes_the_model_does_not_take_or_cannot_scan_are_said():
    df = _people()
    r = counterfactual_flip(df, [], lambda f: np.zeros(len(f)))
    assert r["not_applicable"] is True and r["reason_code"] == NOT_A_MODEL_INPUT
    capped = counterfactual_flip(
        df, ["origin"], lambda f: np.zeros(len(f)), base_scores=np.zeros(len(df))
    )
    assert capped["available"] is False and capped["reason_code"] == NOTHING_SCANNABLE
    assert "capped at 6" in capped["reason"] and capped["model_calls_added"] == 0


# ── one reading for Pulse and the detector ───────────────────────────────


def test_pulse_reports_the_library_reading():
    df = _frame(900, 0.5, 7).rename(columns={"decision": "prediction"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = run_pulse(df, {"protected_attributes": ["group"]})["data"]
    inf = d["individualFairness"]
    lib = knn_consistency(df, df["prediction"], ["group"], exclude=["prediction"])
    assert inf["consistencyScore"] == pytest.approx(lib["consistency"], abs=1e-12)
    assert inf["perGroupConsistency"] == lib["per_group"]
    th = theil_decomposition(df, df["prediction"], ["group"])["worst"]
    assert inf["theil"]["betweenShare"] == pytest.approx(th["between_share"], abs=1e-12)


def _audit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BiasDetector(df, ["group"], prediction_column="decision", **kw).full_audit(
            include_historical=False, include_proxies=False, include_individual=True
        )


def test_the_detector_reads_the_same_figure_as_pulse():
    df = _frame(900, 0.5, 7)
    report = _audit(df)
    ind = report.individual
    assert ind["status"] == "measured"
    assert "individual" in report.modules_run
    assert ind["measured_in"] == "model decisions"
    lib = knn_consistency(df, df["decision"], ["group"], exclude=["decision"])
    assert ind["consistency"]["consistency"] == pytest.approx(lib["consistency"], abs=1e-12)
    assert ind["consistency_level"] in ("below_floor", "critical")
    assert report.to_dict()["individual"]["status"] == "measured"
    assert "individual" in report.metadata["run_manifest"]["thresholds"]


def test_the_detector_reads_the_declared_features_only():
    df = _frame(600, 0.0, 8)
    df["noise"] = np.random.default_rng(8).normal(size=len(df)) * 50
    ind = _audit(df, feature_columns=["x1", "x2"]).individual
    assert ind["consistency"]["features_used"] == ["x1", "x2"]


def test_the_module_is_off_unless_asked_and_says_why_it_could_not_run():
    df = _frame(600, 0.0, 9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = BiasDetector(df, ["group"], prediction_column="decision").full_audit(
            include_historical=False, include_proxies=False
        )
    assert off.individual["status"] == "not_run"
    assert "individual" not in off.modules_run
    three = df.assign(decision=np.arange(len(df)) % 3)
    ind = _audit(three).individual
    assert ind["status"] == "could_not_check" and "3 distinct" in ind["reason"]
    tiny = _audit(_frame(40, 0.0, 9)).individual
    assert tiny["status"] == "could_not_check" and "40" in tiny["reason"]
