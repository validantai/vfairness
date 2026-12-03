"""G-07: anytime-valid betting monitor with e-BH across groups.

betting_fairness_audit pairs each group's observations with its reference's as
they arrive, bets on the paired differences with online Newton steps, reads a
confidence sequence off a grid of candidate gaps and applies e-BH across the
comparisons at every pair. These tests pin the arithmetic on hand-worked
streams and the guarantee on simulated ones: watched after every pair, a stream
with no gap raises an alarm at most about alpha of the time.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.operations.monitoring import betting_fairness_audit
from vfairness.operations.monitoring.betting import _ONS_STEP, _ebh


def _stream(n, rates, shares, seed, base=None):
    rng = np.random.default_rng(seed)
    groups = list(rates)
    g = rng.choice(groups, size=n, p=shares)
    level = np.zeros(n) if base is None else base
    p = np.clip(np.array([rates[x] for x in g]) + level, 0, 1)
    return pd.DataFrame({"g": g, "d": (rng.random(n) < p).astype(int)})


def _comp(out, group):
    return next(c for c in out["comparisons"] if c.get("group") == group)


def test_wealth_follows_the_online_newton_step_by_hand():
    # Reference A and group B alternate, so every B row closes a pair: z = y_B - y_A.
    df = pd.DataFrame({"g": ["A", "B"] * 3, "d": [1, 0, 1, 0, 0, 1]})
    out = betting_fairness_audit(df, "g", decision="d", reference="A")
    zs = [-1.0, -1.0, 1.0]
    lam, a, log_w = 0.0, 1.0, 0.0
    for z in zs:
        log_w += math.log1p(lam * z)
        grad = z / (1 + lam * z)
        a += grad * grad
        lam = min(max(lam + _ONS_STEP * grad / a, -0.5), 0.5)
    c = _comp(out, "B")
    assert c["n_pairs"] == 3
    assert c["log_e_value"] == pytest.approx(log_w, abs=1e-12)
    assert c["gap_estimate"] == pytest.approx(-1 / 3)


def test_ebh_rejects_the_largest_e_values_that_clear_their_step():
    alpha = 0.1
    e = np.array([100.0, 3.0, 25.0, 1.0])  # K = 4: thresholds 40, 20, 13.3, 10
    rej = _ebh(np.log(e), alpha)
    assert rej.tolist() == [True, False, True, False]
    assert not _ebh(np.log(np.array([30.0, 1.0, 1.0, 1.0])), alpha).any()


def test_pairs_take_the_latest_observation_of_each_side():
    # A A A B: the B row pairs with the third A (y=1), never with the first.
    df = pd.DataFrame({"g": ["A", "A", "A", "B", "B", "A"], "d": [0, 0, 1, 1, 0, 0]})
    out = betting_fairness_audit(df, "g", decision="d", reference="A")
    c = _comp(out, "B")
    # pairs: (B=1, A=1) at position 3, then B=0 waits, A=0 arrives -> (0, 0).
    assert c["n_pairs"] == 2
    assert c["gap_estimate"] == pytest.approx(0.0)


def test_a_planted_gap_is_named_below_its_reference_with_a_covering_sequence():
    df = _stream(8000, {"A": 0.35, "B": 0.20, "C": 0.35}, [0.6, 0.2, 0.2], seed=11)
    out = betting_fairness_audit(df, "g", decision="d")
    assert out["status"] == "measured"
    b, c = _comp(out, "B"), _comp(out, "C")
    assert b["reference_group"] == "A" and b["reference_basis"].startswith("most rows")
    assert out["ebh"]["alarm"]
    assert [r["group"] for r in out["ebh"]["rejected_at_alarm"]] == ["B"]
    assert b["state"] == "gap_shown" and b["direction"] == "lower"
    cs = b["confidence_sequence"]
    assert cs["lower"] <= -0.15 <= cs["upper"] < 0
    assert c["state"] == "not_shown"
    assert c["confidence_sequence"]["lower"] <= 0 <= c["confidence_sequence"]["upper"]
    assert out["direction_basis"].startswith("assumed")


def test_the_gap_is_shown_exactly_when_zero_leaves_the_sequence():
    for seed in range(8):
        df = _stream(3000, {"A": 0.3, "B": 0.22, "C": 0.3}, [0.5, 0.25, 0.25], seed)
        out = betting_fairness_audit(df, "g", decision="d", reference="A")
        for c in out["comparisons"]:
            cs = c["confidence_sequence"]
            zero_out = cs["lower"] is None or not (cs["lower"] <= 0 <= cs["upper"])
            assert c["crossed"] == zero_out


def test_the_sequence_only_narrows_along_the_stream():
    # seed 5 is one of the streams (2 in 100 here) whose sequence goes empty early.
    df = _stream(4000, {"A": 0.4, "B": 0.3}, [0.7, 0.3], seed=6)
    c = _comp(betting_fairness_audit(df, "g", decision="d", n_checkpoints=40), "B")
    assert not c["confidence_sequence"]["empty"]
    lows = [t["lower"] for t in c["trajectory"]]
    highs = [t["upper"] for t in c["trajectory"]]
    assert all(b >= a for a, b in zip(lows, lows[1:]))
    assert all(b <= a for a, b in zip(highs, highs[1:]))
    assert c["trajectory"][-1]["lower"] == c["confidence_sequence"]["lower"]
    assert c["trajectory"][0]["lower"] == pytest.approx(-1.0)


def test_watched_after_every_pair_a_null_stream_rarely_alarms():
    alarms = crossed = comps = 0
    for seed in range(60):
        df = _stream(3000, dict.fromkeys("ABCDEF", 0.3), [0.5] + [0.1] * 5, 100 + seed)
        out = betting_fairness_audit(df, "g", decision="d", reference="A")
        alarms += int(out["ebh"]["alarm"])
        crossed += sum(c["crossed"] for c in out["comparisons"])
        comps += len(out["comparisons"])
    # alpha 0.05 over 60 streams: more than 8 alarms has probability below 0.001.
    assert alarms <= 8
    assert crossed / comps <= 0.08


def test_many_null_groups_are_corrected_for_by_ebh():
    # Twenty null comparisons: uncorrected per-group crossings would alarm far
    # more often than alpha; e-BH keeps the stream-wide alarm rate near alpha.
    alarms = 0
    for seed in range(30):
        rates = {f"G{i:02d}": 0.3 for i in range(21)}
        shares = [0.3] + [0.7 / 20] * 20
        df = _stream(6000, rates, shares, 500 + seed)
        out = betting_fairness_audit(df, "g", decision="d", reference="G00")
        alarms += int(out["ebh"]["alarm"])
    assert alarms <= 5


def test_a_rate_drifting_for_everyone_with_unequal_arrivals_stays_quiet():
    # The rate rises from 0.1 to 0.7 for both groups; B arrives a tenth as often.
    # Pairing the k-th B with the k-th A would compare different times.
    alarms = 0
    for seed in range(30):
        n = 6000
        df = _stream(n, {"A": 0.0, "B": 0.0}, [0.9, 0.1], 900 + seed, base=np.linspace(0.1, 0.7, n))
        out = betting_fairness_audit(df, "g", decision="d", reference="A")
        alarms += int(out["ebh"]["alarm"])
    assert alarms <= 5


def test_resuming_on_the_next_batch_continues_the_same_test():
    df = _stream(6000, {"A": 0.3, "B": 0.18, "C": 0.3}, [0.6, 0.2, 0.2], seed=2)
    whole = betting_fairness_audit(df, "g", decision="d")
    first = betting_fairness_audit(df.iloc[:2500], "g", decision="d")
    state = json.loads(json.dumps(first["state"]))  # it must survive JSON
    rest = betting_fairness_audit(df.iloc[2500:], "g", decision="d", resume=state)
    assert rest["rows_before"] == 2500
    for c in whole["comparisons"]:
        r = _comp(rest, c["group"])
        assert r["log_e_value"] == pytest.approx(c["log_e_value"], abs=1e-9)
        assert r["confidence_sequence"] == c["confidence_sequence"]
        assert r["first_crossing"] == c["first_crossing"]
        assert r["n_pairs"] == c["n_pairs"]
        assert r["state"] == c["state"]
    assert rest["ebh"]["alarm_position"] == whole["ebh"]["alarm_position"]


def test_a_resume_from_another_test_is_refused():
    df = _stream(1000, {"A": 0.3, "B": 0.3}, [0.5, 0.5], seed=3)
    st = betting_fairness_audit(df, "g", decision="d")["state"]
    out = betting_fairness_audit(df, "g", decision="d", alpha=0.1, resume=st)
    assert out["status"] == "could_not_check" and "mix two tests" in out["reason"]
    out = betting_fairness_audit(df, "g", decision="d", resume={"schema": "other"})
    assert out["status"] == "could_not_check"


def test_error_rates_skip_unlabelled_rows_and_find_a_planted_gap():
    rng = np.random.default_rng(8)
    n = 8000
    g = rng.choice(["A", "B"], size=n, p=[0.6, 0.4])
    label = rng.integers(0, 2, size=n)
    err = rng.random(n) < np.where(g == "B", 0.25, 0.10)
    pred = np.where(err, 1 - label, label)
    lab = label.astype(float)
    lab[:500] = np.nan
    df = pd.DataFrame({"g": g, "y": lab, "p": pred})
    out = betting_fairness_audit(df, "g", metric="error_rate", label="y", prediction="p")
    assert out["n_rows_used"] == n - 500
    b = _comp(out, "B")
    assert b["state"] == "gap_shown" and b["direction"] == "higher"
    assert out["harm_direction"] == "higher"


def test_declared_intersections_and_references_form_one_family():
    rng = np.random.default_rng(4)
    n = 12000
    sex = rng.choice(["F", "M"], size=n)
    eth = rng.choice(["X", "Y"], size=n)
    p = np.where((sex == "F") & (eth == "Y"), 0.15, 0.35)
    df = pd.DataFrame({"sex": sex, "eth": eth, "d": (rng.random(n) < p).astype(int)})
    out = betting_fairness_audit(
        df,
        ["sex", "eth"],
        decision="d",
        reference={"sex": "M", "eth": "X", "sex + eth": {"sex": "M", "eth": "X"}},
        declared_intersections=[["sex", "eth"]],
    )
    fams = {(c["family"], c["group"]) for c in out["comparisons"]}
    assert ("sex + eth", "sex=F + eth=Y") in fams and ("sex", "F") in fams
    assert out["ebh"]["family_size"] == 5
    named = {r["group"] for r in out["ebh"]["rejected_at_alarm"]}
    assert "sex=F + eth=Y" in named


def test_a_declared_favourable_zero_turns_the_direction_round():
    df = _stream(8000, {"A": 0.35, "B": 0.20}, [0.6, 0.4], seed=21)
    assumed = betting_fairness_audit(df, "g", decision="d")
    flipped = betting_fairness_audit(df, "g", decision="d", favourable_value=0)
    assert flipped["direction_basis"] == "declared"
    assert _comp(assumed, "B")["direction"] == "lower"
    assert _comp(flipped, "B")["direction"] == "higher"


def test_rows_are_read_in_time_order_when_a_time_column_is_named():
    df = _stream(3000, {"A": 0.3, "B": 0.2}, [0.6, 0.4], seed=9)
    df["t"] = np.arange(len(df))
    shuffled = df.sample(frac=1.0, random_state=1)
    a = betting_fairness_audit(df, "g", decision="d", time="t")
    b = betting_fairness_audit(shuffled, "g", decision="d", time="t")
    assert _comp(a, "B")["log_e_value"] == pytest.approx(_comp(b, "B")["log_e_value"])


def test_refusals_and_configuration_errors():
    df = pd.DataFrame({"g": ["A", "B", "A"], "d": [0, 1, 2]})
    out = betting_fairness_audit(df, "g", decision="d")
    assert out["status"] == "could_not_check" and "three" not in out["reason"]
    assert "holds 3 values" in out["reason"]
    ok = pd.DataFrame({"g": ["A", "B"], "d": [0, 1]})
    assert (
        betting_fairness_audit(ok, "g", decision="d", reference="Z")["status"] == "could_not_check"
    )
    with pytest.raises(ConfigurationError):
        betting_fairness_audit(ok, "g")
    with pytest.raises(ConfigurationError):
        betting_fairness_audit(ok, "missing", decision="d")
    with pytest.raises(ConfigurationError):
        betting_fairness_audit(ok, "g", decision="d", alpha=1.5)
    with pytest.raises(ConfigurationError):
        betting_fairness_audit(ok, "g", decision="d", metric="auc")
    with pytest.raises(ConfigurationError):
        betting_fairness_audit(ok, "g", decision="d", grid_step=0.003)


def test_the_sprt_docstring_states_its_alternative():
    from vfairness.evaluation.vfairness_metrics._statistics import sequential_fairness_test

    doc = sequential_fairness_test.__doc__ or ""
    assert "only under the specified alternative" in doc
    assert "betting_fairness_audit" in doc
