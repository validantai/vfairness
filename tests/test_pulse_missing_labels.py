"""A missing 0/1 label is not an unfavourable one.

``_coerce_binary`` fills a missing label with 0, and Pulse used to read every
label-dependent metric (label base rates, error rates, calibration, label noise,
the error cohorts, the ground-truth lens) on those coded rows: a row whose
outcome was never recorded counted as an unfavourable outcome. Rows without a
label now leave every label-dependent reading and are counted per group in
``data.missingLabels``; label-free readings keep every decided row.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.pulse.orchestrator import run_pulse

INPUTS = {"source_kind": "predictive", "protected_attributes": ["group"]}


def _run(df, inputs=INPUTS):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_pulse(df, dict(inputs)).get("data") or {}


def _frame(seed: int = 3, n: int = 800):
    """Group A and B, labels recorded for every A row and for 60% of B's rows.

    Among the recorded labels both groups are favourable about 70% of the time.
    """
    rng = np.random.default_rng(seed)
    g = np.array(["A"] * (n // 2) + ["B"] * (n // 2), dtype=object)
    x = rng.normal(size=n)
    prob = 1 / (1 + np.exp(-(x + 0.85)))
    label = (rng.random(n) < prob).astype(float)
    pred = (prob > 0.5).astype(int)
    lab = label.copy()
    lab[(g == "B") & (rng.random(n) < 0.4)] = np.nan
    df = pd.DataFrame(
        {
            "group": g,
            "x": x,
            "region": rng.choice(["n", "s", "e"], n),
            "tier": rng.choice(["t1", "t2"], n),
            "probability": prob,
            "label": lab,
            "prediction": pred,
        }
    )
    return df


def _base_rates(data):
    blocks = (data.get("labelQuality") or {}).get("labelBaseRates") or []
    block = next(b for b in blocks if b.get("attribute") == "group")
    return {r["group"]: r for r in block["groups"]}


def _card(data, metric):
    return next(m for m in data.get("metrics") or [] if m.get("metric") == metric)


@pytest.fixture(scope="module")
def runs():
    df = _frame()
    labelled = df[df["label"].notna()].reset_index(drop=True)
    return df, _run(df), _run(labelled)


def test_label_base_rate_reads_only_recorded_labels(runs):
    df, data, _ = runs
    rates = _base_rates(data)
    for grp in ("A", "B"):
        recorded = df.loc[(df["group"] == grp) & df["label"].notna(), "label"]
        assert rates[grp]["n"] == len(recorded)
        assert rates[grp]["labelBaseRate"] == pytest.approx(recorded.mean())
    # Coded as 0, B's 40% unlabelled rows dragged its rate to about 0.42.
    assert rates["B"]["labelBaseRate"] > 0.6


def test_missing_labels_are_counted_per_group(runs):
    df, data, _ = runs
    ml = data["missingLabels"]
    assert ml["rowsDecided"] == len(df)
    assert ml["rowsWithoutLabel"] == int(df["label"].isna().sum())
    groups = {g["group"]: g for g in ml["perAttribute"][0]["groups"]}
    for grp in ("A", "B"):
        sub = df[df["group"] == grp]
        assert groups[grp]["n"] == len(sub)
        assert groups[grp]["nWithoutLabel"] == int(sub["label"].isna().sum())
    assert groups["A"]["nWithoutLabel"] == 0


def test_label_dependent_cards_equal_the_labelled_rows_and_label_free_ones_keep_every_row(runs):
    df, data, data_lab = runs
    eo = _card(data, "equal_opportunity_difference")
    eo_lab = _card(data_lab, "equal_opportunity_difference")
    assert eo["value"] == pytest.approx(eo_lab["value"])
    assert eo["rowsWithoutLabelLeftOut"] == int(df["label"].isna().sum())
    dp = _card(data, "demographic_parity_difference")
    rate = df.groupby("group")["prediction"].mean()
    assert abs(dp["value"]) == pytest.approx(abs(rate["A"] - rate["B"]))
    assert "rowsWithoutLabelLeftOut" not in dp


def test_decision_rows_stay_whole(runs):
    df, data, _ = runs
    row = next(r for r in data["perVariable"] if r["attribute"] == "group")
    sizes = {g["label"]: g["n"] for g in row["groups"]}
    assert sizes == {"A": 400, "B": 400}


def test_error_cohorts_and_ground_truth_lens_read_the_labelled_rows(runs):
    df, data, _ = runs
    cohorts = data.get("cohorts") or {}
    assert cohorts.get("available") is True, cohorts.get("reason")
    lab = df[df["label"].notna()]
    err = float((lab["prediction"] != lab["label"]).mean())
    assert cohorts["baselineErrorRate"] == pytest.approx(err)
    inter = data.get("intersectional") or {}
    assert "groundTruthLens" in inter or inter.get("skipped")


def test_frames_with_every_label_carry_no_missing_label_block():
    df = _frame()
    df["label"] = df["label"].fillna(1.0)
    data = _run(df)
    assert "missingLabels" not in data


def test_intersectional_cells_read_every_row_and_findings_the_labelled_rows():
    df = _frame(seed=5, n=1600)
    df["band"] = np.random.default_rng(9).choice(["y", "o"], len(df))
    data = _run(df, {"source_kind": "predictive", "protected_attributes": ["group", "band"]})
    inter = data["intersectional"]
    assert not inter.get("skipped"), inter.get("reason")
    lens = inter["groundTruthLens"]
    assert lens["rowsRead"] == int(df["label"].notna().sum())
    assert inter["findings"] == lens.get("findings")
    for cell in inter["allGroups"]:
        assert cell.get("groundTruthRate") is None
        assert cell.get("falsePositiveRate") is None
    assert inter["overallRate"] == pytest.approx(df["prediction"].mean())
