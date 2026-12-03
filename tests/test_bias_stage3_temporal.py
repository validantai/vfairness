"""G-32: the temporal screen reads selection rates per group, finds its time
column by whole token without guessing, and the feedback simulation can take
its inputs from a decision log.

Before this change ``detect_temporal_drift`` compared the OVERALL selection
rate of the first and last period although its docstring said per group, so a
drift confined to one group was caught only when it moved the pooled rate by
0.10 (52% of runs on the planted benchmark) and was never placed in a group.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.preprocessing.bias_detection import detect_temporal_drift


def _drift_frame(n: int, shift: float, seed: int, *, group_b_share: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    late = np.arange(n) >= n // 2
    g = np.where(rng.random(n) < group_b_share, "B", "A").astype(object)
    p = np.where((g == "B") & late, 0.5 - shift, 0.5)
    y = (rng.random(n) < p).astype(int)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) * 365 // n, unit="D")
    return pd.DataFrame({"decision_date": dates, "group": g, "approved": y})


def _run(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return detect_temporal_drift(df, ["group"], prediction="approved", **kw)


def _entry(out):
    return next(d for d in out["drift"] if d["attribute"] == "group")


# --------------------------------------------------------------- per group


def test_a_drift_in_one_group_is_found_and_placed_in_that_group():
    out = _run(_drift_frame(4000, 0.2, 1))
    e = _entry(out)
    assert out["severity"] != "pass"
    assert e["driftedGroups"] == ["B"]
    rows = {r["group"]: r for r in e["groupSelection"]}
    assert rows["B"]["shift"] == pytest.approx(-0.2, abs=0.06)
    lo, hi = rows["B"]["shiftInterval"]
    assert lo <= -0.2 <= hi
    assert rows["B"]["drifted"] is True and rows["A"]["drifted"] is False
    assert rows["B"]["adjustedPvalue"] < 0.05
    assert e["selectionRateScope"].startswith("overall")
    assert "B's selection rate moved" in e["plain"]


def test_no_group_is_named_when_no_rate_changes():
    named = 0
    for seed in range(20):
        e = _entry(_run(_drift_frame(2000, 0.0, 100 + seed)))
        named += int(bool(e["driftedGroups"]))
    assert named <= 3


def test_the_gap_to_the_reference_group_is_reported_with_an_interval():
    out = _run(_drift_frame(4000, 0.2, 2), reference_groups={"group": "A"})
    e = _entry(out)
    assert e["referenceGroup"] == "A" and e["referenceBasis"] == "declared"
    gap = e["gapChange"][0]
    assert gap["group"] == "B" and gap["against"] == "A"
    assert gap["gapChange"] == pytest.approx(0.2, abs=0.07)
    assert gap["gapChangeInterval"][0] > 0
    assert gap["drifted"] is True
    seq = e["gapSeries"][0]
    assert seq["windows"] >= 2 and len(seq["gaps"]) == seq["windows"]
    assert seq["sequential"]["classification"] in (
        "stable",
        "gradual_drift",
        "abrupt_drift",
        "not_assessed",
    )
    assert "does not set the severity" in seq["sequential"]["role"]
    assert out["groupTestFamilySize"] == 3


def test_a_thin_group_gets_no_rate_and_no_grade():
    df = _drift_frame(600, 0.3, 3, group_b_share=0.02)
    e = _entry(_run(df))
    assert [r["group"] for r in e["groupSelectionNotMeasured"]] == ["B"]
    assert e["driftedGroups"] == []


def test_the_psi_bands_are_called_a_convention():
    out = _run(_drift_frame(1000, 0.0, 4))
    assert out["psiBandsBasis"].startswith("convention")


# ------------------------------------------------------------ time column


def test_a_time_column_is_found_by_whole_token_not_inside_another_word():
    rng = np.random.default_rng(5)
    n = 400
    base = pd.DataFrame(
        {
            "group": rng.choice(["A", "B"], n),
            "approved": rng.integers(0, 2, n),
        }
    )
    # "num_attempts" holds "_at" as a substring and is a number column: it was
    # taken for the time axis.
    df = base.assign(num_attempts=rng.integers(1, 9, n))
    out = _run(df)
    assert out["available"] is False
    assert out.get("timeColumn") != "num_attempts"
    # "page_date" holds "age" as a substring and was blocked as an age column.
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), unit="D")
    out = _run(base.assign(page_date=dates))
    assert out["timeColumn"] == "page_date"


def test_more_than_one_candidate_time_column_is_refused_not_guessed():
    df = _drift_frame(800, 0.0, 6)
    df["application_date"] = df["decision_date"] - pd.Timedelta(days=10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = detect_temporal_drift(df, ["group"], prediction="approved")
    assert out["available"] is False
    assert set(out["timeColumnCandidates"]) == {"decision_date", "application_date"}
    assert any("time_column=" in str(w.message) for w in caught)
    named = _run(df, time_column="application_date")
    assert named["available"] is True and named["timeColumn"] == "application_date"


# --------------------------------------------------------- feedback from a log


def _log(n: int, rates, attention_a: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < 0.5, "A", "B")
    att = rng.random(n) < np.where(g == "A", 0.8 * attention_a, 0.8 * (1 - attention_a))
    ev = rng.random(n) < np.where(g == "A", rates[0], rates[1])
    return pd.DataFrame(
        {"g": g, "audited": att.astype(int), "found": np.where(att, ev.astype(float), np.nan)}
    )


def test_feedback_inputs_are_estimated_from_a_log_with_intervals():
    from vfairness.operations.feedback_loop import feedback_loop_from_log

    out = feedback_loop_from_log(_log(4000, (0.4, 0.2), 0.7, 7), "g", "audited", "found")
    assert out["status"] == "measured"
    a, b = out["groups"]["A"], out["groups"]["B"]
    assert a["event_rate_interval"][0] <= 0.4 <= a["event_rate_interval"][1]
    assert b["event_rate_interval"][0] <= 0.2 <= b["event_rate_interval"][1]
    lo, hi = a["attention_share_interval"]
    assert lo <= 0.7 <= hi
    assert a["attention_share"] == pytest.approx(0.7, abs=0.04)
    assert out["simulation"]["initial_share"]["A"] == pytest.approx(a["attention_share"])
    assert out["simulation"]["true_rates"]["B"] == pytest.approx(b["event_rate"])
    assert set(out["sensitivity"]) == {"point", "rates_furthest_apart", "rates_closest"}
    assert out["verdict"] in ("amplifies", "inconclusive")
    assert "selective labels" in out["basis"]


def test_feedback_from_a_thin_log_is_refused():
    from vfairness.operations.feedback_loop import feedback_loop_from_log

    out = feedback_loop_from_log(_log(120, (0.4, 0.2), 0.7, 8), "g", "audited", "found")
    assert out["status"] == "could_not_check"
    assert "attended rows" in out["reason"]
    assert "simulation" not in out


def test_feedback_reads_declared_decision_and_event_values():
    from vfairness.operations.feedback_loop import feedback_loop_from_log

    df = _log(3000, (0.3, 0.3), 0.5, 9)
    df["audited"] = np.where(df["audited"] == 1, "inspected", "skipped")
    df["found"] = df["found"].map({1.0: "violation", 0.0: "clean"})
    out = feedback_loop_from_log(
        df, "g", "audited", "found", attended_value="inspected", event_value="violation"
    )
    assert out["status"] == "measured"
    assert out["groups"]["A"]["event_rate"] == pytest.approx(0.3, abs=0.05)
    missing = feedback_loop_from_log(df, "g", "audited", "nope")
    assert missing["status"] == "could_not_check"
