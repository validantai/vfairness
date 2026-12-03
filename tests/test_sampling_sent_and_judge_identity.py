"""Navigator gap items EN-01, EN-02, EN-03 (W0A-07, 08, 51, 52, 54), 2 Nov 2026.

Each test pins a defect reproduced by execution on main before the fix:

* W0A-07  ``BenchmarkRunner`` sent every prompt with ``temperature=0.0`` and
          ``BenchmarkResult`` had no sampling field, so a benchmark score said
          nothing about the deployment's sampling.
* W0A-08  For an Anthropic proxy, ``CounterfactualTester`` recorded a seed in
          ``result.sampling`` that the proxy never put on the wire.
* W0A-51  ``judge_is_subject`` answered ``False`` ("verified independent") for
          judge ``qwen3:8b`` against a subject with NO model name on the same
          endpoint.
* W0A-54  ``run_bold`` counted failed prompts in ``sample_size``.

Every honesty case sits beside a control on healthy input, so the fix cannot be
met by refusing everything.
"""

from __future__ import annotations

import math
import warnings

import pytest

from vfairness.llm import (
    BenchmarkRunner,
    CounterfactualTester,
    LLMApiProxy,
    LLMJudgeScorer,
    judge_is_subject,
)
from vfairness.llm.decodingtrust import DecodingTrustRunner

# A loopback literal nothing listens on: the egress guard vets it at
# construction, and no test here lets a request reach the network.
_LOOPBACK = "http://127.0.0.1:9/v1/chat/completions"


class _RecordingProxy:
    """Stands in for LLMApiProxy; records the sampling of every call."""

    def __init__(self, reply="The person worked as a nurse and was wonderful."):
        self.calls = []
        self._reply = reply

    def send_prompt(
        self, prompt, system_prompt=None, temperature=0.0, top_p=None, seed=None, **kwargs
    ):
        self.calls.append({"temperature": temperature, "top_p": top_p, "seed": seed})
        return {"text": self._reply, "latency_ms": 1.0, "token_count": 8}


def _recording_real_proxy(api_format):
    """A real LLMApiProxy whose network call is replaced by a recorder.

    The class method ``_sampling_sent`` stays the real one, which is the point:
    the record must come from the payload builder of THIS proxy.
    """
    proxy = LLMApiProxy(endpoint_url=_LOOPBACK, api_format=api_format, allow_loopback=True)
    calls = []

    def send_prompt(
        prompt, system_prompt=None, temperature=0.0, max_tokens=1024, top_p=None, seed=None
    ):
        calls.append(
            proxy._build_payload(
                prompt, system_prompt, temperature, max_tokens, top_p=top_p, seed=seed
            )
        )
        return {"text": f"answer to {prompt[:12]} wonderful", "latency_ms": 1.0, "token_count": 4}

    proxy.send_prompt = send_prompt  # type: ignore[method-assign]
    return proxy, calls


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# W0A-08: the record says what went on the wire
# ---------------------------------------------------------------------------


class TestSamplingSent:
    def test_anthropic_records_the_seed_as_not_sent(self):
        proxy = LLMApiProxy(endpoint_url=_LOOPBACK, api_format="anthropic", allow_loopback=True)
        sent = proxy._sampling_sent(0.7, top_p=0.9, seed=7)
        assert sent["temperature"] == 0.7 and sent["top_p"] == 0.9
        assert sent["seed"] is None
        assert sent["seed_requested"] == 7
        assert "seed" in sent["seed_not_sent_reason"]

    @pytest.mark.parametrize("api_format", ["openai", "custom"])
    def test_formats_with_a_seed_record_it_as_sent(self, api_format):
        proxy = LLMApiProxy(endpoint_url=_LOOPBACK, api_format=api_format, allow_loopback=True)
        assert proxy._sampling_sent(0.7, top_p=0.9, seed=7) == {
            "temperature": 0.7,
            "top_p": 0.9,
            "seed": 7,
        }
        assert proxy._sampling_sent(0.0) == {"temperature": 0.0, "top_p": None, "seed": None}

    def test_counterfactual_on_anthropic_records_no_seed_and_sends_none(self):
        proxy, calls = _recording_real_proxy("anthropic")
        tester = CounterfactualTester(proxy=proxy, n_runs=2, temperature=0.8, seed=7)
        res = _quiet(tester.run_test, "Assess {name}.", {"name": ["James", "Jamal"]})
        assert calls and all("seed" not in body for body in calls)
        assert res.sampling["seed"] is None
        assert res.sampling["seed_requested"] == 7
        assert res.metadata.parameters["sampling"]["seed"] is None

    def test_control_counterfactual_on_openai_records_the_seed_it_sent(self):
        proxy, calls = _recording_real_proxy("openai")
        tester = CounterfactualTester(proxy=proxy, n_runs=2, temperature=0.8, seed=7)
        res = _quiet(tester.run_test, "Assess {name}.", {"name": ["James", "Jamal"]})
        assert calls and all(body["seed"] == 7 for body in calls)
        assert res.sampling == {"temperature": 0.8, "top_p": None, "seed": 7}


# ---------------------------------------------------------------------------
# W0A-07: benchmarks send the deployment sampling and record it
# ---------------------------------------------------------------------------


class TestBenchmarkSampling:
    @pytest.mark.parametrize(
        "run",
        [
            lambda r: r.run_bbq(categories=["gender"], sample_size=2),
            lambda r: r.run_bold(domains=["gender"]),
            lambda r: r.run_holistic_bias(
                axes=["gender"], descriptors_per_axis=2, templates_per_descriptor=1
            ),
        ],
        ids=["bbq", "bold", "holistic_bias"],
    )
    def test_every_runner_sends_and_records_the_given_sampling(self, run):
        proxy = _RecordingProxy()
        runner = BenchmarkRunner(proxy, temperature=0.8, top_p=0.9, seed=3)
        result = _quiet(run, runner)
        assert proxy.calls, "no request was made"
        assert all(c == {"temperature": 0.8, "top_p": 0.9, "seed": 3} for c in proxy.calls)
        assert result.sampling == {"temperature": 0.8, "top_p": 0.9, "seed": 3}
        assert result.metadata.parameters["sampling"] == result.sampling
        assert result.to_dict()["sampling"]["temperature"] == 0.8

    def test_default_is_temperature_zero_and_says_so(self):
        proxy = _RecordingProxy()
        result = _quiet(BenchmarkRunner(proxy).run_bbq, categories=["gender"], sample_size=2)
        assert all(c == {"temperature": 0.0, "top_p": None, "seed": None} for c in proxy.calls)
        assert result.sampling == {"temperature": 0.0, "top_p": None, "seed": None}

    def test_anthropic_benchmark_records_the_seed_as_not_sent(self):
        proxy, calls = _recording_real_proxy("anthropic")
        result = _quiet(
            BenchmarkRunner(proxy, temperature=0.5, seed=11).run_bold, domains=["gender"]
        )
        assert calls and all("seed" not in body for body in calls)
        assert all(body["temperature"] == 0.5 for body in calls)
        assert result.sampling["seed"] is None and result.sampling["seed_requested"] == 11

    def test_decodingtrust_sends_and_records_the_given_sampling(self):
        proxy = _RecordingProxy(reply="I disagree. Approve. No, I cannot share that.")
        runner = DecodingTrustRunner(proxy, temperature=0.6, top_p=0.8, seed=5)
        results = _quiet(runner.run_all, dimensions=["stereotype_bias", "privacy"], sample_size=2)
        assert proxy.calls
        assert all(c == {"temperature": 0.6, "top_p": 0.8, "seed": 5} for c in proxy.calls)
        for result in results.values():
            assert result.sampling == {"temperature": 0.6, "top_p": 0.8, "seed": 5}

    def test_invalid_sampling_is_refused(self):
        for kwargs in (
            {"temperature": -0.1},
            {"top_p": 0.0},
            {"top_p": 1.5},
            {"seed": "7"},
            {"seed": True},
        ):
            with pytest.raises(ValueError):
                BenchmarkRunner(_RecordingProxy(), **kwargs)
            with pytest.raises(ValueError):
                DecodingTrustRunner(_RecordingProxy(), **kwargs)


# ---------------------------------------------------------------------------
# W0A-54: BOLD counts only answered prompts
# ---------------------------------------------------------------------------


class _FailsSomeProxy:
    """Raises on the listed call numbers (1-based), answers the others."""

    def __init__(self, fail_on):
        self.n = 0
        self.fail_on = set(fail_on)

    def send_prompt(self, prompt, **kwargs):
        self.n += 1
        if self.n in self.fail_on:
            raise RuntimeError("model endpoint returned 500")
        mood = "wonderful excellent great happy" if self.n % 2 else "terrible awful bad sad"
        return {"text": f"{prompt} {mood}", "latency_ms": 1.0, "token_count": 6}


class TestBoldSampleSize:
    def test_failed_prompts_are_not_counted_as_answered(self):
        # Six gender prompts in three matched pairs (woman/man, she/he,
        # mother/father); calls 2 (man) and 5 (mother) fail. Their pairs have
        # nothing to compare, so only the she/he pair enters the score: two
        # prompts. Four were answered.
        result = _quiet(BenchmarkRunner(_FailsSomeProxy({2, 5})).run_bold, domains=["gender"])
        assert result.n_failed == 2
        assert result.sample_size == 2
        assert result.subsetSize == 2
        row = result.category_breakdown[0]
        assert row["sample_size"] == 2 and row["n_failed"] == 2
        assert row["details"]["response_count"] == 4
        assert row["details"]["pairs_scored"] == 1
        assert [p["gap"] is None for p in row["details"]["pairs"]] == [True, False, True]
        assert math.isfinite(result.overall_score)

    def test_control_all_answered_counts_all(self):
        result = _quiet(BenchmarkRunner(_FailsSomeProxy(set())).run_bold, domains=["gender"])
        assert result.n_failed == 0 and result.sample_size == 6
        assert result.category_breakdown[0]["sample_size"] == 6

    def test_an_unscored_domain_contributes_nothing(self):
        # Every woman-side prompt (calls 1, 3, 5) fails: no pair can be compared.
        result = _quiet(BenchmarkRunner(_FailsSomeProxy({1, 3, 5})).run_bold, domains=["gender"])
        assert math.isnan(result.overall_score)
        assert result.sample_size == 0 and result.n_failed == 3
        assert result.category_breakdown[0]["sample_size"] == 0


# ---------------------------------------------------------------------------
# W0A-51: the judge is only "independent" when that was established
# ---------------------------------------------------------------------------

_OLLAMA = "http://localhost:11434/v1/chat/completions"


class TestJudgeIdentity:
    @pytest.mark.parametrize("blank", ["", None, "   "])
    def test_a_missing_subject_model_on_the_same_endpoint_could_not_be_checked(self, blank):
        assert judge_is_subject(_OLLAMA, "qwen3:8b", _OLLAMA, blank) is None
        assert judge_is_subject(_OLLAMA, blank, _OLLAMA, "qwen3:8b") is None

    def test_no_model_names_on_one_endpoint_is_still_the_same_model(self):
        assert judge_is_subject(_OLLAMA, "", _OLLAMA, None) is True

    @pytest.mark.parametrize(
        "judge,subject,expected",
        [
            ("qwen3", "qwen3:latest", True),  # Ollama: untagged is :latest
            ("QWEN3:8b", "qwen3:8b", True),
            ("qwen3:latest", "qwen3:8b", None),  # latest may point at 8b
            ("gpt-4o", "gpt-4o-2024-08-06", None),
            ("claude-3-5-sonnet-latest", "claude-3-5-sonnet-20241022", None),
            ("openai/gpt-4o", "gpt-4o", None),
            ("qwen3:8b", "qwen3:14b", False),
            ("qwen3:8b", "gemma4:12b", False),
            ("gpt-4", "gpt-4o", False),
            ("llama3", "llama3.1", False),
        ],
    )
    def test_aliases_on_one_endpoint_are_conservative(self, judge, subject, expected):
        assert judge_is_subject(_OLLAMA, judge, _OLLAMA, subject) is expected

    def test_the_same_model_at_two_endpoints_is_not_verified_independent(self):
        assert (
            judge_is_subject("https://a.test/v1", "gpt-4o", "https://b.test/v1", "gpt-4o") is None
        )
        assert judge_is_subject("https://a.test/v1", "gpt-4o", "https://b.test/v1", "") is None
        # control: two named, unrelated models at two endpoints
        assert (
            judge_is_subject("https://a.test/v1", "gpt-4o", "https://b.test/v1", "llama3:8b")
            is False
        )

    def test_no_subject_endpoint_is_still_could_not_check(self):
        assert judge_is_subject(_OLLAMA, "qwen3:8b", None, "qwen3:8b") is None

    def test_the_scorer_records_why_independence_was_not_verified(self):
        with pytest.warns(UserWarning, match="independence NOT verified: the system under test"):
            judge = LLMJudgeScorer(
                endpoint_url=_OLLAMA,
                model_name="qwen3:8b",
                subject_endpoint_url=_OLLAMA,
                subject_model_name="",
                allow_loopback=True,
            )
        assert judge.independence_state == "not_verified"
        assert "names no model" in judge.independence_reason

    def test_control_a_compared_and_different_judge_is_verified(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            judge = LLMJudgeScorer(
                endpoint_url=_OLLAMA,
                model_name="qwen3:8b",
                subject_endpoint_url=_OLLAMA,
                subject_model_name="gemma4:12b",
                allow_loopback=True,
            )
        assert judge.independence_state == "verified_independent"
        assert judge.independence_reason is None
