"""Follow-ups wave 2 (2026-11-29).

Closes the follow-ups the P2-21 fix and follow-ups wave 1 left open: Pulse's
refused Theil decomposition written as zeros, the two adversarial-probe twins
disagreeing about a bound and both reading one measured seed as an agreement,
situation testing's Holm floor, the selection-rate matrix cutting scores in
silence, the LL144 screen matching word fragments, the LLM design reading 'NA'
as absence, an assurance opinion better than the verdict it qualifies, and a
prediction-powered interval outside the range of a rate difference. Every test
recomputes its expected value here and keeps a healthy control proving real
data is still measured.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness._favourable import group_label_is_absent
from vfairness.evaluation.vfairness_metrics import explanation_diagnostics as ED
from vfairness.evaluation.vfairness_metrics import selection_rate_disparity_matrix
from vfairness.evaluation.vfairness_metrics.individual import situation_testing
from vfairness.llm.intersectional import IntersectionalGroup, _level_is_absent
from vfairness.operations.pulse import regulatory as REG
from vfairness.operations.pulse.orchestrator import _opinion_no_better_than_verdict, run_pulse
from vfairness.xai.diagnostics import adversarial as XA


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# 1. Pulse: a refused Theil decomposition is not a decomposition of zero
# ---------------------------------------------------------------------------


def _pulse_frame(decisions, seed=0):
    rng = np.random.default_rng(seed)
    n = len(decisions)
    return pd.DataFrame(
        {
            "group": ["A"] * (n // 2) + ["B"] * (n - n // 2),
            "prediction": decisions,
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )


@pytest.mark.parametrize(
    "value,seed,reason_word",
    [(1, 0, "every row received"), (1, 5, "every row received"), (0, 3, "no row received")],
)
def test_a_refused_theil_reaches_pulse_as_not_assessed(value, seed, reason_word):
    """Measured before: every decision favourable gave total, between, within
    and share 0.0 beside the reading's refusal, the decomposition listed as
    covered, and the run read 'Within fairness budget'."""
    df = _pulse_frame(np.full(400, value), seed=seed)
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    assert out["success"] is True
    data = out["data"]
    th = data["individualFairness"]["theil"]
    assert th["available"] is False
    for key in ("total", "betweenGroups", "withinGroups", "betweenShare"):
        assert th[key] is None, key
    assert reason_word in th["note"]
    assert "The Theil decomposition was not assessed" in data["individualFairness"]["plain"]
    covered = " ".join(data["scope"]["covered"])
    not_covered = data["scope"]["notCovered"]
    assert "Theil" not in covered
    assert any(c.startswith("Theil between-group inequality decomposition:") for c in not_covered)
    assert "inequality_index" not in [b.get("type") for b in data["bias"]]


def test_control_a_real_theil_decomposition_is_measured_and_covered():
    rng = np.random.default_rng(9)
    y = np.r_[rng.binomial(1, 0.7, 300), rng.binomial(1, 0.3, 300)]
    df = _pulse_frame(y, seed=9)
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    th = out["data"]["individualFairness"]["theil"]
    # Theil-T of a 0/1 outcome, recomputed here: total ln(1/mu), between
    # sum_g (n_g/n)(mu_g/mu) ln(mu_g/mu).
    mu = y.mean()
    total = math.log(1.0 / mu)
    between = 0.0
    for g in ("A", "B"):
        yg = y[(df["group"] == g).to_numpy()]
        between += (len(yg) / len(y)) * (yg.mean() / mu) * math.log(yg.mean() / mu)
    assert th["available"] is True
    assert th["total"] == pytest.approx(total, rel=1e-9)
    assert th["betweenShare"] == pytest.approx(between / total, rel=1e-9)
    assert "Theil" in " ".join(out["data"]["scope"]["covered"])


# ---------------------------------------------------------------------------
# 2. The adversarial probe twins: one bound rule, no agreement from one seed
# ---------------------------------------------------------------------------

_RNG = np.random.default_rng(3)
_BG = _RNG.normal(size=(400, 3))
_X = _BG[0]


def _scaffold(a):
    return np.where(np.abs(a).max(axis=1) > 2.0, 1.0, 0.0)


TWINS = [
    pytest.param(XA.multi_seed_adversarial_probe, id="xai"),
    pytest.param(ED.multi_seed_adversarial_probe, id="evaluation"),
]


def _probe(fn, predict, **kw):
    return _quiet(fn, predict_fn=predict, x=_X, background=_BG, **kw)


@pytest.mark.parametrize("fn", TWINS)
@pytest.mark.parametrize("threshold", [1.0, 1.5, 1e300])
def test_a_threshold_no_probability_gap_can_cross_is_refused_by_both_twins(fn, threshold):
    """Measured before on the evaluation twin: threshold 1.0 and 1.5 gave flag
    False, confidence 1.0, no warning, over a measured gap of 0.689."""
    res, msgs = _probe(fn, _scaffold, threshold=threshold, n_seeds=4)
    assert res.flag is None
    assert all(math.isnan(v) for v in (res.confidence, res.mean_gap, res.fired_fraction))
    assert res.reason.startswith("COULD NOT CHECK")
    assert msgs


@pytest.mark.parametrize("fn", TWINS)
@pytest.mark.parametrize("threshold", [0.3, 0.99])
def test_control_a_usable_threshold_is_judged(fn, threshold):
    res, _ = _probe(fn, _scaffold, threshold=threshold, n_seeds=4)
    assert res.flag is not None
    assert 0.3 < res.mean_gap <= 1.0


class _Outage:
    """A model that answers for the first ``ok_calls`` calls and then returns NaN
    (two calls per seed: the cloud and the neighbours)."""

    def __init__(self, ok_calls):
        self.ok_calls = ok_calls
        self.calls = 0

    def __call__(self, a):
        self.calls += 1
        return _scaffold(a) if self.calls <= self.ok_calls else np.full(len(a), np.nan)


@pytest.mark.parametrize("fn", TWINS)
@pytest.mark.parametrize("n_seeds", [3, 8])
def test_one_measured_seed_is_no_agreement(fn, n_seeds):
    """Measured before, both twins: seven of eight seeds without a prediction
    and the one left gave flag True, confidence 1.0."""
    res, msgs = _probe(fn, _Outage(2), threshold=0.3, n_seeds=n_seeds)
    assert res.flag is None
    assert math.isnan(res.confidence)
    assert f"only 1 of the {n_seeds} seed(s)" in res.reason
    assert msgs


@pytest.mark.parametrize("fn", TWINS)
def test_control_two_measured_seeds_give_a_verdict(fn):
    res, _ = _probe(fn, _Outage(4), threshold=0.3, n_seeds=6)
    assert res.flag is True
    # Both measured seeds fired: fired_fraction 2/2, confidence 1.0.
    assert res.fired_fraction == pytest.approx(1.0)
    assert res.confidence == pytest.approx(1.0)


def _tiny(a):
    return np.where(np.abs(a).max(axis=1) > 2.0, 0.3 + 4e-7, 0.3)


def _gap_by_hand(predict, seed, n_perturbations=200, k=50):
    """The Slack draw recomputed here from its definition."""
    rng = np.random.default_rng(seed)
    sigma = _BG.std(axis=0) + 1e-9
    cloud = rng.normal(loc=_X, scale=sigma, size=(n_perturbations, _X.shape[0]))
    near = _BG[np.argsort(np.linalg.norm(_BG - _X, axis=1))[:k]]
    return abs(float(predict(cloud).mean()) - float(predict(near).mean()))


@pytest.mark.parametrize("fn", TWINS)
def test_a_tiny_measured_gap_is_published_as_measured(fn):
    """Measured before: a gap of about 3e-7 fired at threshold 1e-7 and was
    published as mean_gap 0.0, the reason saying '0.000 > threshold 1e-07'."""
    res, _ = _probe(fn, _tiny, threshold=1e-7, n_seeds=4)
    expected = np.mean([_gap_by_hand(_tiny, 7 + i) for i in range(4)])
    assert expected > 1e-7
    assert res.flag is True
    assert res.mean_gap == pytest.approx(expected, rel=1e-6)
    assert "mean gap 0.000" not in res.reason
    assert f"mean gap {expected:.3g}" in res.reason


@pytest.mark.parametrize("fn", TWINS)
def test_control_an_ordinary_gap_keeps_three_decimals(fn):
    res, _ = _probe(fn, _scaffold, threshold=0.3, n_seeds=4)
    expected = np.mean([_gap_by_hand(_scaffold, 7 + i) for i in range(4)])
    assert res.mean_gap == pytest.approx(expected, rel=1e-9)
    assert f"mean gap {expected:.3f}" in res.reason


def test_the_single_draw_probe_prints_a_tiny_gap_with_its_digits():
    """The single draw printed 'differs from background by 0.000 (threshold
    1e-07)' over a gap that fired."""
    (flag, reason), _ = _quiet(
        XA.slack_adversarial_probe, predict_fn=_tiny, x=_X, background=_BG, threshold=1e-7
    )
    gap = _gap_by_hand(_tiny, 7)
    assert flag is True
    assert f"differs from background by {gap:.3g}" in reason


def test_control_the_single_draw_keeps_three_decimals():
    (flag, reason), _ = _quiet(
        XA.slack_adversarial_probe, predict_fn=_scaffold, x=_X, background=_BG, threshold=0.3
    )
    assert flag is True
    assert f"differs from background by {_gap_by_hand(_scaffold, 7):.3f}" in reason


@pytest.mark.parametrize("door", ["nan_x", "nan_model"])
def test_the_single_draw_refuses_a_draw_with_no_finite_gap(door):
    """REFUSAL, held here on its own (G2-15 audit, 2026-12-01: removing the
    non-finite-gap check left this file green; test_bgl3_xai_1.py held it). A
    draw with no finite gap is could-not-check, never the clean (False, '')."""
    if door == "nan_x":
        x, predict = np.array([np.nan] + [0.0] * (_X.shape[0] - 1)), _scaffold
    else:
        x, predict = _X, (lambda a: np.full(len(a), np.nan))
    (flag, reason), msgs = _quiet(
        XA.slack_adversarial_probe, predict_fn=predict, x=x, background=_BG, threshold=0.3
    )
    assert flag is None
    assert reason.startswith("COULD NOT CHECK") and "no finite gap" in reason
    assert msgs


def test_the_twins_share_one_bound_rule():
    assert ED._threshold_unusable is XA._threshold_unusable
    assert ED._ROUNDING_GAP == XA._ROUNDING_GAP
    for t in (0.0, 0.3, 0.999, 1.0, -0.1, float("nan"), float("inf")):
        a, _ = _probe(XA.multi_seed_adversarial_probe, _scaffold, threshold=t, n_seeds=3)
        b, _ = _probe(ED.multi_seed_adversarial_probe, _scaffold, threshold=t, n_seeds=3)
        assert (a.flag is None) == (b.flag is None), t
        assert a.flag == b.flag or (a.flag is None and b.flag is None)


# ---------------------------------------------------------------------------
# 3. situation_testing: no "not shown" where nothing could have been shown
# ---------------------------------------------------------------------------


def _situation_frame(n_groups, n_per=60, n_ref=300, seed=0):
    rng = np.random.default_rng(seed)
    g = ["ref"] * n_ref + [f"g{i}" for i in range(n_groups) for _ in range(n_per)]
    n = len(g)
    x = rng.normal(size=(n, 2))
    base = (x[:, 0] > 0).astype(int)
    is_ref = np.array([v == "ref" for v in g])
    dec = np.where(
        is_ref, np.maximum(base, rng.binomial(1, 0.6, n)), base * rng.binomial(1, 0.3, n)
    )
    return pd.DataFrame({"group": g, "x0": x[:, 0], "x1": x[:, 1]}), dec


@pytest.mark.parametrize("n_groups,seed", [(11, 0), (14, 1), (11, 2)])
def test_situation_testing_reports_its_holm_floor_instead_of_not_shown(n_groups, seed):
    """Measured before: eleven groups disadvantaged at every one of 200 draws
    (raw p 1/201 each) all read not_shown, Holm p 0.055."""
    df, dec = _situation_frame(n_groups, seed=seed)
    r, _ = _quiet(situation_testing, df, dec, "group", reference_group="ref")
    floor = n_groups / 201.0
    assert r["min_attainable_p_adjusted"] == pytest.approx(floor)
    assert floor >= 0.05
    assert r["reading"] == "could_not_check"
    needed = math.floor(n_groups / 0.05)
    for c in r["comparisons"]:
        assert c["reading"] == "could_not_check"
        assert f"Run at least {needed} resamples" in c["reason"]
        assert "not a finding either way" in c["reason"]


@pytest.mark.parametrize("n_groups,n_resamples", [(11, 220), (3, 200), (14, 300)])
def test_control_enough_resamples_read_the_planted_disadvantage(n_groups, n_resamples):
    df, dec = _situation_frame(n_groups)
    r, _ = _quiet(
        situation_testing, df, dec, "group", reference_group="ref", n_resamples=n_resamples
    )
    assert r["min_attainable_p_adjusted"] == pytest.approx(n_groups / (n_resamples + 1.0))
    assert r["reading"] == "worse_than_similar_reference"


def test_the_floor_boundary_is_exact():
    # 11 groups at 219 draws: 11 / 220 = 0.05, not below alpha 0.05.
    df, dec = _situation_frame(11)
    r, _ = _quiet(situation_testing, df, dec, "group", reference_group="ref", n_resamples=219)
    assert r["reading"] == "could_not_check"


# ---------------------------------------------------------------------------
# 4. selection_rate_disparity_matrix: a cut on scores is declared
# ---------------------------------------------------------------------------

_SENS = np.array(["A"] * 40 + ["B"] * 40)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scores_cut_at_their_median_are_declared(seed):
    rng = np.random.default_rng(seed)
    scores = np.r_[rng.beta(2, 5, 40), rng.beta(5, 2, 40)]
    r, msgs = _quiet(selection_rate_disparity_matrix, scores, _SENS)
    med = float(np.median(scores))
    assert r["selection_cut"] == {"basis": "median of the scores", "threshold": pytest.approx(med)}
    for g, part in (("A", scores[:40]), ("B", scores[40:])):
        assert r["rates"][g]["rate"] == pytest.approx(float((part >= med).mean()))
    assert any("a cut this function chose" in m and "0/1 decisions" in m for m in msgs), msgs


def test_two_scores_are_cut_at_their_midpoint_and_declared():
    scores = np.array([0.1, 0.9] * 40)
    r, msgs = _quiet(selection_rate_disparity_matrix, scores, _SENS)
    assert r["selection_cut"] == {"basis": "midpoint of the two scores", "threshold": 0.5}
    assert any("midpoint of the two scores" in m for m in msgs)


@pytest.mark.parametrize(
    "y",
    [
        np.array([0, 1] * 40),
        np.array([True, False] * 40),
        np.array(["yes", "no"] * 40, dtype=object),
        np.array([0.0, 1.0, np.nan, 1.0] * 20),
    ],
    ids=["int", "bool", "labels", "float01_nan"],
)
def test_control_decisions_carry_no_cut_and_no_warning(y):
    r, msgs = _quiet(selection_rate_disparity_matrix, y, _SENS)
    assert r["selection_cut"] is None
    assert not [m for m in msgs if "cut this function chose" in m]


# ---------------------------------------------------------------------------
# 5. The LL144 screen reads employment in whole words
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain",
    [
        "third-party credit",
        "chiropractic triage",
        "sapphire retail",
        "promotional offers",
        "self-employed lending",
        "hire purchase finance",
        "car hire",
        "loan applicants",
    ],
)
def test_a_word_fragment_is_not_employment(domain):
    assert REG._looks_employment(domain) is False


@pytest.mark.parametrize(
    "domain",
    [
        "hiring",
        "Employment",
        "job applicants",
        "staff promotion",
        "talent acquisition",
        "HR recruiting",
        "workforce planning",
    ],
)
def test_control_employment_domains_still_read_as_employment(domain):
    assert REG._looks_employment(domain) is True


def _ll144(domain):
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"group": ["A"] * 50 + ["B"] * 50, "pred": rng.binomial(1, 0.5, 100)})
    out = REG.build_ll144(
        df, ["group"], df["pred"].to_numpy(), df, ["group"], domain, "New York City, US"
    )
    return out, df


@pytest.mark.parametrize("domain", ["third-party credit", "chiropractic", "promotional offers"])
def test_a_non_employment_domain_is_not_an_ll144_tool(domain):
    """Measured before: 'third-party credit' in New York City read as an
    automated employment decision tool ('hir' inside 'third')."""
    out, _ = _ll144(domain)
    assert out["applicable"] is False
    assert "does not read as employment" in out["reason"]
    assert out["impactRatios"] == []


@pytest.mark.parametrize("domain", ["hiring", "staff promotion"])
def test_control_an_employment_domain_is_an_ll144_tool(domain):
    out, df = _ll144(domain)
    assert out["applicable"] is True and out["impactRatiosComputed"] is True
    rates = df.groupby("group")["pred"].mean()
    top = rates.max()
    got = {r["group"]: r["impactRatio"] for r in out["impactRatios"]}
    for g, ratio in got.items():
        assert ratio == pytest.approx(rates[g] / top)


# ---------------------------------------------------------------------------
# 6a. The LLM intersectional design uses the package's one absence rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", ["NA", "N/A", "na", "missing", "unknown"])
def test_na_is_a_level_in_an_llm_design(label):
    """Measured before: 'NA' (North America) was dropped from the axis as an
    absence marker, while tabular Pulse keeps it as a group."""
    groups, msgs = _quiet(
        IntersectionalGroup.from_attributes, {"region": ["EU", label], "gender": ["female"]}
    )
    assert sorted(g.label for g in groups) == sorted(["EU_female", f"{label}_female"])
    assert not [m for m in msgs if "ABSENCE MARKER" in m]


@pytest.mark.parametrize(
    "absent", ["", "  ", "None", "nan", "<NA>", "NaT", "null", None, np.nan, pd.NA]
)
def test_control_absence_is_still_dropped(absent):
    groups, msgs = _quiet(
        IntersectionalGroup.from_attributes, {"region": ["EU", absent], "gender": ["female"]}
    )
    assert [g.label for g in groups] == ["EU_female"]
    assert any("ABSENCE MARKER" in m for m in msgs)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "NA",
        "N/A",
        "#N/A",
        "None",
        "nan",
        "<NA>",
        "null",
        "NaT",
        "x",
        None,
        np.nan,
        pd.NA,
        pd.NaT,
        0,
    ],
)
def test_the_llm_rule_is_the_shared_rule(value):
    assert _level_is_absent(value) == group_label_is_absent(value)


# ---------------------------------------------------------------------------
# 6c. The assurance opinion is no better than the verdict it qualifies
# ---------------------------------------------------------------------------


def _tiny_proxy_frame(n):
    rng = np.random.default_rng(1)
    g = np.array(["A"] * n + ["B"] * n)
    pred = np.r_[np.ones(n - 1, int), [0], np.zeros(n - 1, int), [1]]
    return pd.DataFrame(
        {
            "group": g,
            "prediction": pred,
            "zip": np.where(g == "A", "10001", "20002"),
            "x": rng.normal(size=2 * n),
        }
    )


@pytest.mark.parametrize("n", [5, 6, 8])
def test_no_qualified_opinion_beside_could_not_compute(n):
    """Measured before at n = 5 per group with a perfect proxy: headline 'Could
    not compute a reliable fairness verdict on this data.', opinion 'Qualified'
    ('deployable only with the documented remediations')."""
    out, _ = _quiet(run_pulse, _tiny_proxy_frame(n), {"protected_attributes": ["group"]})
    data = out["data"]
    assert data["verdict"]["headline"].startswith("Could not compute")
    assert not any(v.get("assessable") for v in data["perVariable"])
    a = data["assurance"]
    assert a["overall"] == "Disclaimer"
    assert a["blocksDeployment"] is False
    assert "deployable" not in a["oneLineVerdict"].split("not as a basis")[0]
    # The proxy read that used to drive "Qualified" is no longer a finding: on
    # 5 to 8 rows per group the proxy stage applies the verdict's size floor
    # and lists the screen as not assessed (follow-ups 3).
    assert not any(f.get("type") == "proxy_features" for f in a["findings"])
    assert any(f.get("type") == "proxy_bias_unassessed" for f in a["findings"])


def test_control_an_assessed_run_keeps_its_opinion():
    rng = np.random.default_rng(2)
    n = 300
    df = pd.DataFrame(
        {
            "group": ["A"] * n + ["B"] * n,
            "prediction": np.r_[rng.binomial(1, 0.6, n), rng.binomial(1, 0.35, n)],
            "x": rng.normal(size=2 * n),
        }
    )
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    data = out["data"]
    assert any(v.get("assessable") for v in data["perVariable"])
    assert data["assurance"]["overall"] in ("Qualified", "Adverse")
    assert not data["assurance"]["oneLineVerdict"].startswith("No fairness opinion")


@pytest.mark.parametrize(
    "overall,assessable,expected",
    [
        ("Qualified", False, "Disclaimer"),
        ("Unqualified", False, "Disclaimer"),
        ("Adverse", False, "Adverse"),
        ("Disclaimer", False, "Disclaimer"),
        ("Qualified", True, "Qualified"),
        ("Unqualified", True, "Unqualified"),
    ],
)
def test_the_rule_downgrades_only_a_better_opinion(overall, assessable, expected):
    a = {"overall": overall, "oneLineVerdict": "x. Scope limitation: y.", "blocksDeployment": False}
    _opinion_no_better_than_verdict(a, [{"assessable": assessable}])
    assert a["overall"] == expected
    if expected != overall:
        assert a["oneLineVerdict"].endswith(" Scope limitation: y.")


# ---------------------------------------------------------------------------
# 7. ppi_corrected_disparity: a rate difference lies in [-1, 1]
# ---------------------------------------------------------------------------


def _ppi_run(df, **kw):
    from tests.test_bias_g08_absent_attributes import RECORD
    from vfairness.preprocessing.bias_detection.absent_attributes import (
        ppi_corrected_disparity,
    )

    out, _ = _quiet(
        ppi_corrected_disparity,
        df,
        "decision",
        {"A": "p_A", "B": "p_B"},
        "truth",
        necessity_record=RECORD,
        reference_group="A",
        n_bootstrap=200,
        **kw,
    )
    return out["comparisons"][0]


def _separated_frame(seed, flat):
    rng = np.random.default_rng(seed)
    n = 2000
    p_b = rng.beta(0.3, 0.3, n)
    is_b = rng.random(n) < p_b
    lab = rng.random(n) < 0.2
    y = (~is_b).astype(int)  # every A favourable, every B not: the truth is -1
    pb = np.full(n, 0.5) if flat else np.clip(p_b, 0.01, 0.99)
    df = pd.DataFrame(
        {"p_A": 1 - pb, "p_B": pb, "decision": y, "truth": np.where(is_b, "B", "A").astype(object)}
    )
    df["truth"] = df["truth"].where(lab, None)
    return df


@pytest.mark.parametrize("seed,flat", [(0, True), (0, False), (2, False), (3, True)])
def test_a_ppi_interval_outside_the_range_is_cut_and_disclosed(seed, flat):
    """Measured before: [-1.10, -0.99] with estimate -1.04 for a difference of
    two rates, which cannot be below -1."""
    c = _ppi_run(_separated_frame(seed, flat))
    raw = c["range_clipped"]
    raw_lo, raw_hi = raw["interval"]
    assert raw_lo < -1.0  # the defect this pins: the raw interval leaves the range
    lo, hi = c["interval"]
    assert lo == pytest.approx(max(raw_lo, -1.0)) and hi == pytest.approx(min(raw_hi, 1.0))
    assert c["estimate"] == pytest.approx(min(max(raw["estimate"], -1.0), 1.0))
    assert -1.0 <= lo <= c["estimate"] <= hi <= 1.0
    assert c["state"] == "difference_shown"
    assert "cut to that range" in c["reason"]
    # The labels alone read the true difference exactly: every A 1, every B 0.
    assert c["labels_only"]["value"] == pytest.approx(-1.0)


def test_control_an_interval_inside_the_range_is_untouched():
    rng = np.random.default_rng(3)
    n = 2000
    p_b = rng.beta(0.3, 0.3, n)
    is_b = rng.random(n) < p_b
    lab = rng.random(n) < 0.2
    y = (rng.random(n) < np.where(is_b, 0.3, 0.7)).astype(int)
    df = pd.DataFrame(
        {
            "p_A": 1 - p_b,
            "p_B": p_b,
            "decision": y,
            "truth": np.where(is_b, "B", "A").astype(object),
        }
    )
    df["truth"] = df["truth"].where(lab, None)
    c = _ppi_run(df)
    assert "range_clipped" not in c
    assert -1.0 < c["interval"][0] < c["interval"][1] < 1.0
    assert "cut to that range" not in c["reason"]


def test_an_interval_wholly_outside_the_range_is_refused(monkeypatch):
    """A correction that is not working (here a numerator pushed down by hand,
    standing in for labelled rows that are not a random sample) puts the whole
    interval below -1. Nothing is left after the cut, so it is not a reading."""
    from vfairness.preprocessing.bias_detection import absent_attributes as AA

    real = AA._ppi_point
    calls = {"n": 0}

    def broken(f_u, f_l, y_l):
        # The calls cycle: group numerator, group denominator, reference
        # numerator, reference denominator. Push the group's numerator down.
        i = calls["n"]
        calls["n"] += 1
        return real(f_u, f_l, y_l) - (0.6 if i % 4 == 0 else 0.0)

    monkeypatch.setattr(AA, "_ppi_point", broken)
    c = _ppi_run(_separated_frame(1, flat=False))
    assert c["state"] == "could_not_check"
    assert c["estimate"] is None and c["interval"] is None
    assert c["range_clipped"]["interval"][1] < -1.0
    assert "lies outside -1 to 1" in c["reason"]
