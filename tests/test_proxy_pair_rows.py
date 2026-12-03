"""Pulse's proxy stage reads each pair on its own rows (2026-11-30).

The stage was handed the complete-row frame: only the rows where EVERY chosen
protected attribute is recorded. On the recruitment fixture (2,700 rows,
disability_status absent on 2,386 and religion on 864) that kept 204 rows, and
employment_gap_months, which stands in for gender at p about 1.5e-21 on every
row, was not found: the recall gate fell from 18 to 17. Gender is recorded on
every row; its pairs were read on the rows that happened to record disability.

Each (feature, attribute) pair is now read on the rows where that attribute and
that feature are recorded, with the size floor applied to those rows. A pair
under the floor is could-not-check, never "no link", and every link says how
many rows it was read on and how many lacked the attribute. Expected values are
recomputed here; healthy controls show complete data is read as before.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.operations.pulse.orchestrator import _proxies, _proxy_family, run_pulse


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _eps2(x: np.ndarray, g: np.ndarray) -> float:
    """Eta squared less the share its k - 1 levels explain by chance."""
    x = np.asarray(x, dtype=float)
    levels = pd.unique(g)
    k, n = len(levels), len(x)
    ss_t = float(((x - x.mean()) ** 2).sum())
    ss_b = sum(float((g == lv).sum()) * (x[g == lv].mean() - x.mean()) ** 2 for lv in levels)
    eta2 = ss_b / ss_t
    return max(0.0, eta2 - (k - 1) / (n - k) * (1.0 - eta2))


def _stand_in_frame(seed: int = 7, n: int = 400, recorded: float = 0.1) -> pd.DataFrame:
    """Gender on every row; religion on about ``recorded`` of them; ``gap``
    shifted by 0.6 standard deviations for one gender; four random features."""
    rng = np.random.default_rng(seed)
    g = rng.permutation(np.array(["F"] * (n // 2) + ["M"] * (n // 2)))
    rel = rng.choice(["R1", "R2"], n).astype(object)
    rel[rng.random(n) >= recorded] = None
    d = {"gender": g, "religion": rel, "gap": rng.normal(0, 1, n) + 0.6 * (g == "F")}
    for i in range(4):
        d[f"c{i}"] = rng.choice(["x", "y", "z"], n)
    d["prediction"] = rng.binomial(1, 0.5, n)
    return pd.DataFrame(d)


def _gap_gender(px):
    return [
        p
        for p in px["proxies"]
        if p.get("feature") == "gap" and p.get("protectedAttribute") == "gender"
    ]


# ---------------------------------------------------------------------------
# 1. A stand-in seen only once the rows lacking OTHER attributes are kept
# ---------------------------------------------------------------------------


def test_premise_the_stand_in_is_invisible_on_the_complete_rows():
    """On the rows recording both attributes, gap and gender are not linked at
    0.05 even before any correction; on every row they are, far below it."""
    df = _stand_in_frame()
    sub = df[df["religion"].notna()]
    assert 25 <= len(sub) <= 60
    p_sub = stats.f_oneway(sub.gap[sub.gender == "F"], sub.gap[sub.gender == "M"]).pvalue
    p_all = stats.f_oneway(df.gap[df.gender == "F"], df.gap[df.gender == "M"]).pvalue
    assert p_sub > 0.05
    assert p_all < 1e-6


def test_a_pair_is_read_on_the_rows_recording_its_own_attribute():
    df = _stand_in_frame()
    n, n_rel = len(df), int(df["religion"].notna().sum())
    out = _quiet(
        _proxies,
        df,
        ["gender", "religion"],
        y_pred=df["prediction"].to_numpy(),
        pred_col="prediction",
    )
    (link,) = _gap_gender(out)
    assert link["rows"] == n
    assert link["rowsAttributeUnrecorded"] == 0
    assert link["pValueAdjusted"] < 0.05
    fam = _quiet(_proxy_family, df, ["gap"], ["gender", "religion"])
    expected = _eps2(df["gap"].to_numpy(), df["gender"].to_numpy())
    assert fam[("gap", "gender")]["strength"] == pytest.approx(expected, rel=1e-9)
    # The religion pair is read on the rows that record religion, and says so.
    assert fam[("gap", "religion")]["rows"] == n_rel
    assert fam[("gap", "religion")]["rowsAttributeUnrecorded"] == n - n_rel
    rel_sub = df[df["religion"].notna()]
    assert fam[("gap", "religion")]["strength"] == pytest.approx(
        _eps2(rel_sub["gap"].to_numpy(), rel_sub["religion"].to_numpy()), rel=1e-9
    )
    cov = out["attributeCoverage"]
    assert cov["gender"] == {"rowsRecorded": n, "rowsUnrecorded": 0}
    assert cov["religion"] == {"rowsRecorded": n_rel, "rowsUnrecorded": n - n_rel}
    assert f"'religion' {n - n_rel}" in out["summary"]
    assert "read on the rows where both are recorded" in out["summary"]


def test_run_pulse_finds_the_stand_in_on_the_rows_recording_gender():
    """The model-decision path: run_pulse hands the stage every decided row.
    Restoring the complete-row frame at the call turns this red (sabotage)."""
    df = _stand_in_frame()
    out = _quiet(run_pulse, df, {"protected_attributes": ["gender", "religion"]})
    data = out["data"]
    (link,) = _gap_gender(data["proxies"])
    assert link["rows"] == len(df)
    assert link["pValueAdjusted"] < 0.05
    notes = " ".join(b["detail"] for b in data["dataPreparation"]["binning"])
    assert "proxy screen reads each feature / attribute pair where both are recorded" in notes


def test_the_data_only_audit_finds_the_stand_in_too():
    df = _stand_in_frame().drop(columns=["prediction"])
    out = _quiet(
        run_pulse,
        df,
        {
            "protected_attributes": ["gender", "religion"],
            "ingestion_mode": "file_without_predictions",
        },
    )
    data = out["data"]
    assert data["sourceKind"] == "data_only"
    (link,) = _gap_gender(data["proxies"])
    assert link["rows"] == len(df)
    assert any(f.get("feature") == "gap" and f.get("attribute") == "gender" for f in data["bias"])
    notes = " ".join(b["detail"] for b in data["dataPreparation"]["binning"])
    assert "pair on the rows where both are recorded" in notes


# ---------------------------------------------------------------------------
# 2. A pair whose own rows fall under the floor is could-not-check
# ---------------------------------------------------------------------------


def _floor_frame(seed: int = 3) -> pd.DataFrame:
    """Religion recorded on 200 of 300 rows (two groups of 100); feature ``x``
    recorded on 15 of those 200 and on every row lacking religion. On its 15
    rows ``x`` follows religion exactly."""
    rng = np.random.default_rng(seed)
    n = 300
    g = rng.permutation(np.array(["F"] * 150 + ["M"] * 150))
    rel = np.array(["R1"] * 100 + ["R2"] * 100 + [None] * 100, dtype=object)
    x = np.full(n, None, dtype=object)
    on = np.r_[np.arange(8), 100 + np.arange(7)]
    x[on] = np.where(rel[on] == "R1", "u", "v")
    x[200:] = rng.choice(["u", "v"], 100)
    return pd.DataFrame({"gender": g, "religion": rel, "x": x, "noise": rng.normal(0, 1, n)})


def test_a_pair_under_the_floor_on_its_own_rows_is_could_not_check():
    df = _floor_frame()
    out = _quiet(_proxies, df, ["gender", "religion"])
    assert not [
        p
        for p in out["proxies"]
        if p.get("feature") == "x" and p.get("protectedAttribute") == "religion"
    ]
    (entry,) = [
        e
        for e in out["crosswalkNotAssessed"]
        if e["feature"] == "x" and e["protectedAttribute"] == "religion"
    ]
    assert entry["strength"] is None
    assert entry["rows"] == 15
    assert entry["rowsAttributeUnrecorded"] == 100
    assert "could not check" in entry["reason"]
    assert "15 row(s)" in entry["reason"]
    # The attribute itself is screened (two groups of 100), so it is not
    # under attributesNotAssessed: only this pair is.
    assert not out["attributesNotAssessed"]
    # Not counted as tested, so it cannot be read as "not significant".
    fam = _quiet(_proxy_family, df, ["x", "noise"], ["gender", "religion"])
    tested = sum(1 for link in fam.values() if link["pValueAdjusted"] is not None)
    assert out["pairsTested"] == tested
    assert fam[("x", "religion")]["pValueAdjusted"] is None
    # Without the floor the 15 rows would have read as a strong link: a 2 x 2
    # table of 8 and 7 in perfect agreement.
    on = df["x"].notna() & df["religion"].notna()
    t = pd.crosstab(df["x"][on], df["religion"][on]).to_numpy()
    assert t.shape == (2, 2) and int(t.sum()) == 15
    assert stats.chi2_contingency(t, correction=False)[1] < 0.001


def test_control_the_same_feature_against_a_well_covered_attribute_is_measured():
    df = _floor_frame()
    fam = _quiet(_proxy_family, df, ["x"], ["gender"])
    link = fam[("x", "gender")]
    rows = int(df["x"].notna().sum())
    assert link["rows"] == rows == 115
    assert link["rowsAttributeUnrecorded"] == 0
    assert link["rowsFeatureUnrecorded"] == len(df) - rows
    assert np.isfinite(link["strength"]) and link["pValue"] is not None


# ---------------------------------------------------------------------------
# 3. Healthy controls: complete data, and noise with missing cells
# ---------------------------------------------------------------------------


def test_control_on_a_complete_frame_every_pair_reads_every_row():
    rng = np.random.default_rng(21)
    n = 120
    g = rng.permutation(np.array(["A"] * n + ["B"] * n))
    zipc = np.where((g == "A") == (rng.random(2 * n) < 0.85), "u", "v")
    df = pd.DataFrame({"group": g, "zip": zipc, "c0": rng.choice(["x", "y", "z"], 2 * n)})
    out = _quiet(_proxies, df, ["group"])
    (z,) = [p for p in out["proxies"] if p["feature"] == "zip"]
    assert z["rows"] == 2 * n and z["rowsAttributeUnrecorded"] == 0
    p = stats.chi2_contingency(pd.crosstab(df["zip"], df["group"]).to_numpy())[1]
    assert z["pValue"] == pytest.approx(p, rel=1e-9)
    assert out["attributeCoverage"] == {"group": {"rowsRecorded": 2 * n, "rowsUnrecorded": 0}}
    assert "unrecorded per attribute" not in out["summary"]
    assert out["pairsTested"] == 2


def test_noise_with_missing_protected_cells_stays_near_alpha():
    """Thirty runs of ten random features against three attributes, 50 rows per
    group, each attribute unrecorded on 30 percent of rows at random. Reading
    each pair on more rows must not let chance links through: at a run-level
    rate of 0.05 more than 5 of 30 has binomial probability 0.003."""
    attrs = ["a1", "a2", "a3"]
    hits = 0
    for seed in range(30):
        rng = np.random.default_rng(700 + seed)
        n = 50
        d = {a: rng.permutation(np.array(["A"] * n + ["B"] * n)).astype(object) for a in attrs}
        for a in attrs:
            d[a][rng.random(2 * n) < 0.3] = None
        for i in range(5):
            d[f"c{i}"] = rng.choice(["x", "y", "z"], size=2 * n)
            d[f"z{i}"] = rng.normal(0, 1, 2 * n)
        out = _quiet(_proxies, pd.DataFrame(d), attrs)
        hits += bool([p for p in out["proxies"] if p.get("protectedAttribute") in attrs])
    assert hits <= 5
