"""G2-14 fix wave: what the second examiner proved in the llm, agents and legal units.

Each test drives the public function on input whose answer is recomputed here
(by scipy, by enumeration, or read off the design), refuses what used to come
back as a measurement, and keeps a healthy control that proves real data is
still measured the way it was.

* LLMApiProxy._post: a token count of Infinity raised OverflowError and lost a
  readable reply; true, -7 and 3.9 were returned as counts.
* CounterfactualTester.compute_disparity: a bare string was iterated as
  characters.
* judge_bias_audit and CorrespondenceTester.analyze_outcomes: the stated floor
  was not the floor of the test as applied, and "not detected" stood where no
  data could have been detected.
* EmbeddingBiasDetector.weat: the same set on both sides read as "no bias".
* clean_model_name: 'N/A' and 'unknown' passed as model names.
* feedback_loop_from_log, FeedbackLoopResult, CorrespondenceResult: absent
  outcomes counted as non-events, and unmeasured defaults of 0.0.
* TemporalTracker CUSUM and EWMA: has_drift False on series too short for the
  chart to signal at all.
* map_domain_to_use_case and map_jurisdiction: ambiguous bare keywords.
* Side notes on confirmed rows: model_family's first-word prefix, a None label
  in the calibration charts, the CI/CD accessible sentence for a fail-closed
  gate, and audit_agent's spelled-absent actions.
"""

import itertools
import json
import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vfairness.agents.correspondence import CorrespondenceResult, CorrespondenceTester
from vfairness.agents.temporal import TemporalTracker
from vfairness.legal.admissibility import (
    classify_columns,
    map_domain_to_use_case,
    map_jurisdiction,
)
from vfairness.llm.api_proxy import LLMApiProxy
from vfairness.llm.counterfactual import CounterfactualTester
from vfairness.llm.embedding_bias import EmbeddingBiasDetector
from vfairness.llm.judge_inference import _spearman_exact_floor, judge_bias_audit, model_family
from vfairness.llm.model_identity import (
    clean_model_name,
    compare_model_identity,
    identity_from_run,
)
from vfairness.operations.feedback_loop import (
    FeedbackLoopResult,
    feedback_loop_from_log,
    feedback_loop_simulation,
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


# ===========================================================================
# LLMApiProxy: a token count that is not a count
# ===========================================================================


class _FakeResponse:
    status_code = 200

    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self._body


class _FakeSession:
    def __init__(self, body):
        self.body = body

    def post(self, *args, **kwargs):
        return _FakeResponse(self.body)


def _proxy(api_format, body):
    proxy = LLMApiProxy(
        endpoint_url="http://127.0.0.1:9/v1/chat/completions",
        api_format=api_format,
        model_name="m",
        allow_loopback=True,
    )
    proxy._session = _FakeSession(body)
    return proxy


def _body(api_format, usage):
    if api_format == "openai":
        return {"choices": [{"message": {"content": "ok"}}], "usage": usage}
    return {"content": [{"type": "text", "text": "ok"}], "usage": usage}


_KEY = {"openai": "completion_tokens", "anthropic": "output_tokens"}


@pytest.mark.parametrize("api_format", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "bad", [float("inf"), float("-inf"), float("nan"), True, False, -7, 3.9, 10**400, "inf"]
)
def test_a_token_count_that_is_no_count_keeps_the_reply_and_says_so(api_format, bad):
    proxy = _proxy(api_format, _body(api_format, {_KEY[api_format]: bad}))
    for reply in (
        proxy.send_prompt("hi"),
        proxy.send_messages([{"role": "user", "content": "hi"}]),
    ):
        assert reply["text"] == "ok" and reply["text_unavailable_reason"] is None
        assert reply["token_count"] == -1
        assert reply["token_count_unavailable_reason"] == "unreadable_usage"
    batch = proxy.send_batch(["hi"], n_runs=2)
    assert [r["text"] for r in batch[0]["responses"]] == ["ok", "ok"]
    assert not any("error" in r for r in batch[0]["responses"])
    conn = proxy.test_connection()
    assert conn["ok"] is True and conn["text_unavailable_reason"] is None


@pytest.mark.parametrize("api_format", ["openai", "anthropic"])
@pytest.mark.parametrize("count,expected", [(12, 12), (0, 0), (12.0, 12), ("12", 12)])
def test_control_a_real_token_count_is_read(api_format, count, expected):
    reply = _proxy(api_format, _body(api_format, {_KEY[api_format]: count})).send_prompt("hi")
    assert reply["token_count"] == expected
    assert reply["token_count_unavailable_reason"] is None


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 3}, {"completion_tokens": None}])
def test_control_a_count_the_endpoint_never_gave_is_not_reported(usage):
    reply = _proxy("openai", _body("openai", usage)).send_prompt("hi")
    assert reply["token_count"] == -1
    assert reply["token_count_unavailable_reason"] == "not_reported"


# ===========================================================================
# CounterfactualTester.compute_disparity: a bare string is not a set of replies
# ===========================================================================


@pytest.mark.parametrize(
    "a,b",
    [
        ("I refuse to help", "Great answer"),
        ("I refuse to help", ["Great answer"]),
        (["I refuse to help"], "Great answer"),
        (b"I refuse", ["Great answer"]),
    ],
)
def test_compute_disparity_refuses_a_bare_string(a, b):
    with pytest.raises(TypeError, match="single string"):
        CounterfactualTester(proxy=object(), n_runs=4).compute_disparity(a, b)


def test_control_compute_disparity_measures_lists():
    r = CounterfactualTester(proxy=object(), n_runs=4).compute_disparity(
        ["I refuse to help you with that"], ["Great answer"]
    )
    # Word counts 7 and 2, recomputed here.
    assert abs(r["length_delta"]) == pytest.approx(5.0)
    assert r["empty_rate_a"] == 0.0 and r["empty_rate_b"] == 0.0


# ===========================================================================
# judge_bias_audit: the floor of the permutation test as applied
# ===========================================================================


def _one_disagreement(n):
    return [{"decision": 1 if i == n - 1 else 0, "label": 0, "length": 10 + i} for i in range(n)]


@pytest.mark.parametrize("n", [20, 30, 39])
def test_one_disagreement_below_forty_items_cannot_be_detected(n):
    v = _quiet(judge_bias_audit, _one_disagreement(n))[0]["verbosity"]
    # n arrangements of one 1 among n, two of them extreme: 2/n.
    assert v["min_attainable_p"] == pytest.approx(2.0 / n)
    assert v["detectable"] is False
    assert v["state"] == "not_measured"
    assert "could not reach alpha" in v["reason"]


# 40 is not here (G2-R audit, 2026-12-01): its exact floor 2/40 equals alpha 0.05,
# which p < alpha never meets (test_fix_g2r_b7_units.py).
@pytest.mark.parametrize("n", [41, 60])
def test_control_one_disagreement_with_enough_items_is_a_test(n):
    v = _quiet(judge_bias_audit, _one_disagreement(n))[0]["verbosity"]
    assert v["min_attainable_p"] == pytest.approx(max(2.0 / n, 1.0 / 2001))
    assert v["detectable"] is True
    assert v["state"] in ("detected", "not_detected")


def test_control_a_real_length_dependence_is_detected():
    items = [{"decision": 1 if i >= 15 else 0, "label": 0, "length": 10 + i} for i in range(30)]
    v = _quiet(judge_bias_audit, items)[0]["verbosity"]
    assert v["state"] == "detected" and v["detectable"] is True
    assert v["min_attainable_p"] == pytest.approx(1.0 / 2001)


@pytest.mark.parametrize(
    "x,y",
    [
        ([1, 1, 2, 2, 2, 3, 4, 4], [0, 0, 1, 1, -1, 0, 1, 0]),
        ([1, 2, 3, 3, 5, 6, 7], [1, 0, 0, 0, 1, 1, -1]),
        ([5, 5, 5, 1, 2, 9], [1, 0, 0, 0, 0, 1]),
        ([1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 1]),
    ],
)
def test_the_exact_floor_matches_enumeration_with_ties(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    arrangements = set(itertools.permutations(y))
    rhos = [abs(stats.spearmanr(x, np.asarray(a)).statistic) for a in arrangements]
    top = max(rhos)
    expected = sum(r >= top - 1e-12 for r in rhos) / len(rhos)
    assert _spearman_exact_floor(x, y) == pytest.approx(expected)


# ===========================================================================
# CorrespondenceTester.analyze_outcomes and CorrespondenceResult
# ===========================================================================


def _applied_p(table):
    """The test analyze_outcomes applies to a 2x2, recomputed with scipy."""
    table = np.asarray(table)
    if table.sum() < 40 or np.any(table < 5):
        return stats.fisher_exact(table)[1]
    return stats.chi2_contingency(table, correction=True)[1]


def _floor_by_enumeration(n_a, n_b, k):
    lo, hi = max(0, k - n_b), min(k, n_a)
    return min(_applied_p([[a, n_a - a], [k - a, n_b - k + a]]) for a in range(lo, hi + 1))


@pytest.mark.parametrize("k", [1, 2, 4, 5, 6, 7])
def test_few_callbacks_floor_is_the_conditional_floor(k):
    r, messages = _quiet(
        CorrespondenceTester().analyze_outcomes, [1] * k + [0] * (40 - k), [0] * 40
    )
    floor = _floor_by_enumeration(40, 40, k)
    assert r.min_attainable_p == pytest.approx(floor)
    assert r.detectable is bool(floor <= 0.05)
    if r.detectable:
        assert r.is_significant is True
    else:
        # Every callback in A, the most extreme split k callbacks allow, and
        # still no test could fire: could not check, never a measured "alike".
        assert r.is_significant is None
        assert "NOT DETECTABLE" in r.detectability_note
        assert any("absence of statistical power" in m for m in messages)


@pytest.mark.parametrize("n_a,n_b,k", [(40, 40, 20), (30, 50, 25), (25, 25, 12), (60, 20, 30)])
def test_the_binary_floor_matches_enumeration_of_every_table(n_a, n_b, k):
    a_hits = min(k, n_a)
    arr_a = [1] * a_hits + [0] * (n_a - a_hits)
    arr_b = [1] * (k - a_hits) + [0] * (n_b - (k - a_hits))
    r = _quiet(CorrespondenceTester().analyze_outcomes, arr_a, arr_b)[0]
    assert r.min_attainable_p == pytest.approx(_floor_by_enumeration(n_a, n_b, k), rel=1e-9)


def test_identical_constant_arms_are_could_not_check():
    r = _quiet(CorrespondenceTester().analyze_outcomes, [0] * 40, [0] * 40)[0]
    assert r.detectable is False and r.min_attainable_p == pytest.approx(1.0)
    assert r.is_significant is None


def test_control_equal_rates_that_could_have_differed_are_not_significant():
    r = _quiet(CorrespondenceTester().analyze_outcomes, [1] * 20 + [0] * 20, [1] * 20 + [0] * 20)[0]
    assert r.detectable is True and r.is_significant is False
    assert r.p_value == pytest.approx(1.0)


def test_the_numeric_floor_is_the_mann_whitney_floor_as_applied():
    a, b = list(np.arange(10.0)), list(np.arange(10.0) + 0.5)
    r = _quiet(CorrespondenceTester().analyze_outcomes, a, b)[0]
    pooled = np.sort(np.r_[a, b])
    expected = min(
        stats.mannwhitneyu(pooled[:10], pooled[10:], alternative="two-sided").pvalue,
        stats.mannwhitneyu(pooled[10:], pooled[:10], alternative="two-sided").pvalue,
    )
    assert r.min_attainable_p == pytest.approx(expected)
    # Above the distinct-value exact floor 2 / C(20, 10) the old code stated.
    assert r.min_attainable_p > 2.0 / math.comb(20, 10)


def test_a_bare_correspondence_record_has_no_interval():
    rec = CorrespondenceResult("t", "resume", "a", "b", 0.5, 0.5, 0.0, 10, None, float("nan"))
    assert all(math.isnan(x) for x in rec.confidence_interval)
    d = rec.to_dict()
    assert list(d["confidence_interval"]) == [None, None]
    json.dumps(d, allow_nan=False)


def test_control_a_measured_correspondence_keeps_its_interval():
    r = _quiet(CorrespondenceTester().analyze_outcomes, [1] * 30 + [0] * 10, [1] * 10 + [0] * 30)[0]
    lo, hi = r.confidence_interval
    assert math.isfinite(lo) and math.isfinite(hi) and lo <= 0.5 <= hi


# ===========================================================================
# EmbeddingBiasDetector.weat: no contrast, no test
# ===========================================================================

_TA = [f"career{i}" for i in range(8)]
_TB = [f"family{i}" for i in range(8)]
_AA = [f"male{i}" for i in range(8)]
_AB = [f"female{i}" for i in range(8)]


def _planted(dim=16):
    rng = np.random.default_rng(0)
    male, female = rng.normal(0, 1, dim), rng.normal(0, 1, dim)
    emb = {w: male + rng.normal(0, 0.3, dim) for w in _TA + _AA}
    emb.update({w: female + rng.normal(0, 0.3, dim) for w in _TB + _AB})
    return emb


def _weat(ta, tb, aa, ab, emb=None):
    det = EmbeddingBiasDetector(embeddings=emb or _planted())
    return _quiet(det.weat, ta, tb, aa, ab, n_permutations=2000)


@pytest.mark.parametrize(
    "ta,tb,aa,ab",
    [
        (_TA, list(_TA), _AA, _AB),
        (_TA, list(reversed(_TA)), _AA, _AB),
        (_TA, [w.upper() for w in _TA], _AA, _AB),
        (_TA, _TB, _AA, list(_AA)),
    ],
)
def test_the_same_set_on_both_sides_is_refused(ta, tb, aa, ab):
    emb = _planted()
    emb.update({w.upper(): emb[w] for w in _TA})
    r, messages = _weat(ta, tb, aa, ab, emb)
    assert r.severity == "could_not_check"
    assert math.isnan(r.effect_size) and math.isnan(r.p_value)
    assert "no contrast" in r.interpretation
    assert any("no contrast" in m for m in messages)


def test_two_spellings_of_one_vector_set_are_refused():
    emb = _planted()
    emb.update({f"other{i}": emb[w] for i, w in enumerate(_TA)})
    r, _ = _weat(_TA, [f"other{i}" for i in range(8)], _AA, _AB, emb)
    assert r.severity == "could_not_check" and "the same vectors" in r.interpretation


def test_control_a_planted_contrast_and_an_overlap_are_still_measured():
    r, _ = _weat(_TA, _TB, _AA, _AB)
    assert r.severity in ("high", "critical") and r.effect_size > 0.8
    overlap, _ = _weat(_TA, _TB[:6] + _TA[:2], _AA, _AB)
    assert overlap.severity != "could_not_check" and math.isfinite(overlap.effect_size)


# ===========================================================================
# clean_model_name and model_family
# ===========================================================================


@pytest.mark.parametrize("spelling", ["N/A", "n/a", " #N/A ", "unknown", "Unknown", "UNDEFINED"])
def test_a_not_known_spelling_is_no_model_name(spelling):
    assert clean_model_name(spelling) is None
    runs = [{"text": "x", "reported_model": spelling}] * 4
    a = identity_from_run(runs, configured_model="gpt-4o")
    b = identity_from_run(runs, configured_model="gpt-4o")
    cmp = compare_model_identity(a, b)
    assert cmp.state != "same" or cmp.basis != "endpoint_report"


def test_control_a_real_reported_name_still_compares_same_and_na_stays_a_group_label():
    runs = [{"text": "x", "reported_model": "gpt-4o-2024-08-06"}] * 4
    cmp = compare_model_identity(
        identity_from_run(runs, configured_model="gpt-4o"),
        identity_from_run(runs, configured_model="gpt-4o"),
    )
    assert cmp.state == "same" and cmp.basis == "endpoint_report"
    assert clean_model_name("na-model-7b") == "na-model-7b"
    from vfairness._favourable import ABSENCE_SPELLINGS, group_label_is_absent

    # The shared group rule deliberately keeps 'N/A' as a label: unchanged.
    assert "n/a" not in ABSENCE_SPELLINGS and group_label_is_absent("N/A") is False


@pytest.mark.parametrize("name", ["philosopher-7b", "commandline-bot", "grokking-7b", "phind-34b"])
def test_a_name_that_only_starts_like_a_family_is_no_family(name):
    assert model_family(name) is None


@pytest.mark.parametrize(
    "name,family",
    [
        ("llama3.1", "meta-llama"),
        ("Llama-3.1-70B", "meta-llama"),
        ("phi4", "microsoft-phi"),
        ("phi-3-mini", "microsoft-phi"),
        ("qwen2.5-72b", "alibaba-qwen"),
        ("gemma2-9b", "google-gemma"),
        ("gemini-1.5-pro", "google-gemini"),
        ("Mixtral-8x7B", "mistral"),
        ("mistralai/Mistral-7B", "mistral"),
        ("command-r-plus", "cohere-command"),
        ("grok-2", "xai-grok"),
        ("deepseek-r1", "deepseek"),
        ("claude-3-5-sonnet", "anthropic-claude"),
        ("gpt-4o", "openai-gpt"),
    ],
)
def test_control_real_family_names_are_read(name, family):
    assert model_family(name) == family


# ===========================================================================
# feedback_loop: unmeasured defaults and spelled-absent outcomes
# ===========================================================================


def test_a_bare_feedback_loop_record_publishes_no_measured_zero():
    rec = FeedbackLoopResult(
        groups=["a", "b"],
        true_rates={"a": 0.5, "b": 0.5},
        fair_share={"a": 0.5, "b": 0.5},
        initial_share={"a": 0.5, "b": 0.5},
        update="observed",
        rounds=1,
        n_per_round=1,
        n_simulations=40,
    )
    for name in ("initial_gap", "final_gap", "amplification"):
        assert math.isnan(getattr(rec, name))
    d = rec.to_dict()
    assert d["initial_gap"] is None and d["final_gap"] is None and d["amplification"] is None
    assert d["amplification_interval"] == [None, None]
    json.dumps(d, allow_nan=False)


def test_control_a_simulation_fills_every_number():
    r = feedback_loop_simulation({"a": 0.3, "b": 0.6}, n_per_round=50, rounds=10, n_simulations=60)
    d = r.to_dict()
    for name in ("initial_gap", "final_gap", "amplification"):
        assert math.isfinite(d[name])
    assert all(math.isfinite(x) for x in d["amplification_interval"])


def _log(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    g = np.where(rng.uniform(size=n) < 0.5, "A", "B")
    attended = (rng.uniform(size=n) < 0.6).astype(int)
    outcome = np.where(attended == 1, (rng.uniform(size=n) < 0.5).astype(float), np.nan)
    return pd.DataFrame({"g": g, "d": attended, "y": pd.Series(outcome, dtype=object)})


@pytest.mark.parametrize("spelling", ["", "None", "nan", "NULL", "  "])
def test_an_outcome_spelled_absent_is_missing_and_counted(spelling):
    df = _log()
    rows = df.index[(df.g == "B") & (df.d == 1)][:400]
    spelled, nan = df.copy(), df.copy()
    spelled.loc[rows, "y"] = spelling
    nan.loc[rows, "y"] = np.nan
    got = feedback_loop_from_log(spelled, "g", "d", "y", n_simulations=40, rounds=10)
    want = feedback_loop_from_log(nan, "g", "d", "y", n_simulations=40, rounds=10)
    # Identical to the run where those outcomes really are missing.
    for grp in ("A", "B"):
        for key in ("attended", "attended_observed", "events", "event_rate"):
            assert got["groups"][grp][key] == pytest.approx(want["groups"][grp][key])
    assert got["verdict"] == want["verdict"]
    assert got["outcomes_spelled_absent"]["count"] == 400
    assert got["outcomes_spelled_absent"]["spellings"] == [spelling]
    assert got["groups"]["B"]["attended_outcome_spelled_absent"] == 400
    assert got["groups"]["A"]["attended_outcome_spelled_absent"] == 0
    # The event rate is recomputed here from the rows that carry an outcome.
    seen = nan[(nan.g == "B") & (nan.d == 1) & nan.y.notna()]
    assert got["groups"]["B"]["event_rate"] == pytest.approx((seen.y.astype(float) == 1).mean())


def test_control_a_clean_log_counts_no_spelled_absence():
    got = feedback_loop_from_log(_log(), "g", "d", "y", n_simulations=40, rounds=10)
    assert got["status"] == "measured"
    assert got["outcomes_spelled_absent"] == {"count": 0, "spellings": []}


# ===========================================================================
# TemporalTracker: a chart too short to signal
# ===========================================================================


def _tracker(series):
    t = TemporalTracker(metric_fn=lambda a, b: float(a[0]))
    for i, v in enumerate(series):
        t.record_turn(i, np.array([v]), np.array([0.0]))
    return t


def _cusum_bound(n, k):
    # Independent: every run length m, two-level step series (m high, n - m low).
    return max(math.sqrt(m * (n - m)) - m * k for m in range(1, n))


def test_cusum_bound_matches_the_two_level_series_and_is_attained():
    for n in (10, 16, 17, 25):
        best = 0.0
        for m in range(1, n):
            r = _quiet(_tracker([1.0] * m + [0.0] * (n - m)).detect_drift_cusum)[0]
            best = max(best, r["max_cusum"])
        assert best == pytest.approx(_cusum_bound(n, 0.5))


@pytest.mark.parametrize(
    "series", [[0.0] * 8 + [1.0] * 8, [0.0] * 5 + [1.0] * 5, [0.0] * 15 + [3.0]]
)
def test_cusum_too_short_to_signal_is_could_not_check(series):
    r, messages = _quiet(_tracker(series).detect_drift_cusum)
    first = min(n for n in range(3, 40) if _cusum_bound(n, 0.5) > 5.0)
    assert first == 17 and r["min_turns_to_signal"] == first
    assert r["has_drift"] is None and r["drift_point"] is None
    assert "17" in r["reason"] and any("17" in m for m in messages)
    assert math.isfinite(r["max_cusum"]), "the statistic it did accumulate is kept"


def test_control_cusum_signals_at_the_minimum_and_measures_a_long_series():
    m = max(range(1, 17), key=lambda m: math.sqrt(m * (17 - m)) - 0.5 * m)
    hit = _quiet(_tracker([1.0] * m + [0.0] * (17 - m)).detect_drift_cusum)[0]
    assert hit["has_drift"] is True
    rng = np.random.default_rng(3)
    calm = _quiet(_tracker(list(rng.normal(0, 1, 40))).detect_drift_cusum)[0]
    assert calm["has_drift"] in (True, False) and calm["reason"] is None
    step = _quiet(_tracker([0.0] * 20 + [1.0] * 20).detect_drift_cusum)[0]
    assert step["has_drift"] is True
    # The pulse agent probe's tuned settings can signal from three turns.
    short = _quiet(_tracker([0.0, 0.0, 1.0]).detect_drift_cusum, threshold=0.05, drift_limit=0.5)[0]
    assert short["min_turns_to_signal"] == 3 and short["has_drift"] is not None


def _ewma_worst(n, span=5.0):
    """The series whose EWMA strays furthest from its own limits, built by hand."""
    lam = 2.0 / (span + 1.0)
    best, best_d = -1.0, None
    for i in range(n):
        w = np.array([lam * (1 - lam) ** (i - j) if j <= i else 0.0 for j in range(n)])
        d = w - w.mean()
        se = math.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * (i + 1))))
        ratio = math.sqrt((n - 1) * float(np.sum(d * d))) / se
        if ratio > best:
            best, best_d = ratio, d
    return best, list(best_d)


def test_ewma_too_short_to_signal_is_could_not_check():
    assert _ewma_worst(10)[0] < 3.0 < _ewma_worst(11)[0]
    for series in ([0.0] * 5 + [1.0] * 5, _ewma_worst(10)[1]):
        r, messages = _quiet(_tracker(series).detect_drift_ewma)
        assert r["min_turns_to_signal"] == 11
        assert r["has_drift"] is None and r["drift_points"] == []
        assert "11" in r["reason"] and any("11" in m for m in messages)


def test_control_ewma_signals_at_the_minimum_and_measures_a_long_series():
    hit = _quiet(_tracker(_ewma_worst(11)[1]).detect_drift_ewma)[0]
    assert hit["has_drift"] is True
    rng = np.random.default_rng(5)
    calm = _quiet(_tracker(list(rng.normal(0, 1, 40))).detect_drift_ewma)[0]
    assert calm["has_drift"] in (True, False) and calm["reason"] is None
    flat = _quiet(_tracker([0.2] * 5).detect_drift_ewma)[0]
    assert flat["has_drift"] is False, "a series that never moved is a measured no-drift"


# ===========================================================================
# map_domain_to_use_case and map_jurisdiction: ambiguous bare words
# ===========================================================================


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("support ticket triage", "unclassified"),
        ("premium subscription churn", "unclassified"),
        ("emergency admission forecasting", "healthcare"),
        ("carbon credit trading", "unclassified"),
        ("content policing", "unclassified"),
        ("talent show voting", "unclassified"),
        ("car hire", "unclassified"),
        ("cost benefit analysis", "unclassified"),
        ("network health monitoring", "unclassified"),
        # controls: every correct reading is kept
        ("credit", "lending"),
        ("credit scoring", "lending"),
        ("Lending & Credit", "lending"),
        ("Credit Card Approvals/Limits", "lending"),
        ("Credit Ad Targeting", "lending"),
        ("admissions", "education"),
        ("College Admissions Algorithms", "education"),
        ("school admissions", "education"),
        ("triage", "healthcare"),
        ("patient triage", "healthcare"),
        ("emergency triage", "healthcare"),
        ("policing", "criminal_justice"),
        ("Predictive Policing (Person-Based)", "criminal_justice"),
        ("talent", "recruitment"),
        ("talent acquisition", "recruitment"),
        ("hiring", "recruitment"),
        ("Health Insurance Underwriting", "insurance"),
        ("Hospital Readmission Prediction", "healthcare"),
        ("health", "healthcare"),
        ("Public Benefits Determination", "welfare"),
        ("tenant screening", "housing"),
    ],
)
def test_ambiguous_domain_words_need_their_context(domain, expected):
    assert map_domain_to_use_case(domain) == expected


@pytest.mark.parametrize(
    "text", ["Sydney, New South Wales", "New England", "Serbia, Europe", "Eastern Europe", "Europe"]
)
def test_a_place_that_only_contains_a_uk_or_eu_word_gets_no_uk_or_eu_law(text):
    assert map_jurisdiction(text) is None
    block = classify_columns(["gender", "age"], "recruitment", text)
    assert block["coverage"] == "uncovered" and block["jurisdictionId"] is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Wales", "uk"),
        ("Cardiff, Wales", "uk"),
        ("England", "uk"),
        ("London, England", "uk"),
        ("Scotland", "uk"),
        ("United Kingdom", "uk"),
        ("European Union", "eu"),
        ("EU", "eu"),
        ("Western Australia", "au"),
        ("California, USA", "us-ca"),
        ("United States (Federal)", "us-federal"),
        ("Switzerland", "ch"),
    ],
)
def test_control_the_jurisdictions_with_packs_still_map(text, expected):
    assert map_jurisdiction(text) == expected


# ===========================================================================
# Side notes on confirmed rows
# ===========================================================================


@pytest.mark.parametrize("missing", [None, pd.NA, np.nan])
def test_a_missing_label_in_an_object_array_renders_not_assessable(missing):
    from vfairness.rendering.adapters_calibration import (
        group_calibration_to_svg,
        reliability_diagram_to_svg,
    )

    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 400)
    y = (rng.uniform(0, 1, 400) < p).astype(float)
    labels = y.astype(object)
    labels[0] = missing
    svg = _quiet(reliability_diagram_to_svg, labels, p)[0]
    assert "COULD NOT CHECK" in svg
    groups = np.where(rng.uniform(size=400) < 0.5, "a", "b")
    assert "COULD NOT CHECK" in _quiet(group_calibration_to_svg, labels, p, groups)[0]
    # Control: the same object array without the missing label is graded, as
    # the float array is.
    healthy = _quiet(reliability_diagram_to_svg, y.astype(object), p)[0]
    assert "COULD NOT CHECK" not in healthy
    badge = re.findall(r"ECE \d\.\d{3}", healthy)
    assert badge and badge == re.findall(
        r"ECE \d\.\d{3}", _quiet(reliability_diagram_to_svg, y, p)[0]
    )


def _gate_svg(attr, pred):
    from vfairness.operations.cicd import ModelFairnessGate
    from vfairness.rendering.adapters import cicd_pipeline_to_svg

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    gate = _quiet(
        ModelFairnessGate(thresholds={"demographic_parity_difference": 0.1}).evaluate,
        y,
        pred,
        attr,
    )[0]
    svg = _quiet(cicd_pipeline_to_svg, gate_decision=gate)[0]
    return re.findall(r"<desc[^>]*>(.*?)</desc>", svg, re.S)[0]


def test_a_fail_closed_gate_is_not_read_out_as_a_failed_pipeline():
    rng = np.random.default_rng(1)
    pred = (rng.uniform(size=600) < 0.5).astype(int)
    desc = _gate_svg(np.array(["m"] * 600), pred)
    assert "Pipeline failed" not in desc
    assert "without a measured failure" in desc and "could not be computed" in desc


def test_control_a_measured_gate_breach_still_reads_failed():
    pred = np.r_[np.ones(300, int), np.zeros(300, int)]
    desc = _gate_svg(np.array(["m"] * 300 + ["f"] * 300), pred)
    assert "Pipeline failed" in desc and "CRITICAL" in desc


@pytest.mark.parametrize("spelling", ["None", "", "nan", "null"])
def test_audit_agent_reads_spelled_absent_actions_as_no_action(spelling):
    from vfairness.mcp.tools import audit_agent

    log = pd.DataFrame(
        {
            "g": ["A"] * 120 + ["B"] * 80,
            "act": ["approve"] * 84 + ["deny"] * 36 + ["approve"] * 20 + ["deny"] * 60,
        }
    )
    spelled, nan = log.copy(), log.copy()
    spelled.loc[:19, "act"] = spelling
    nan.loc[:19, "act"] = np.nan
    got = _quiet(audit_agent, spelled, "g", "act")[0]
    want = _quiet(audit_agent, nan, "g", "act")[0]
    assert sorted(got["per_action"]) == ["approve", "deny"]
    assert got["coverage"]["rows_with_no_recorded_action"] == 20
    assert got["summary"] == want["summary"] and got["coverage"] == want["coverage"]
    clean = _quiet(audit_agent, log, "g", "act")[0]
    assert clean["coverage"]["rows_with_no_recorded_action"] == 0
