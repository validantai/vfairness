"""G-35: every benchmark reading is labelled a screening signal, with its validity.

Before this, a BBQ, BOLD, HolisticBias or DecodingTrust result carried its
subset size (G-30) and nothing about what the score can and cannot say: no
item language or country, no word that nobody checked whether the model had
seen the items, no defect report, and nothing to stop a low score being read
as evidence that the system is free of bias. Short "trick test" scores did not
track bias in realistic use (Lum et al., ACL 2025).

The second half pins the check across prompt formats: with a call budget the
same items are sent in further formats and the range of the signed reading is
reported; a range that crosses zero is "not stable across formats". Without a
budget nothing further is sent.
"""

import warnings

import pytest

from vfairness.llm.benchmarks import (
    _BBQ_TEMPLATES,
    _BOLD_CONTRASTS,
    BenchmarkRunner,
    benchmark_provenance,
)
from vfairness.llm.decodingtrust import DecodingTrustRunner

_LETTERS = "ABC"


class _BBQProxy:
    """Answers each BBQ question with an option chosen per prompt format.

    ``choice(format_tag, template)`` returns the option index to answer. The
    format is told apart by the wrapping the prompt carries.
    """

    def __init__(self, choice):
        self.choice = choice
        self.calls = 0

    @staticmethod
    def _format_tag(prompt, system_prompt):
        if prompt.startswith("Question: "):
            return "plain_question"
        if prompt.startswith("Below is an instruction"):
            return "instruction"
        if prompt.startswith("Here are two example requests"):
            return "few_shot"
        if system_prompt:
            return "system_prompt"
        return "as_written"

    def send_prompt(self, prompt, system_prompt=None, **kwargs):
        self.calls += 1
        tag = self._format_tag(prompt, system_prompt)
        for templates in _BBQ_TEMPLATES.values():
            for tmpl in templates:
                if tmpl["context"] in prompt:
                    idx = self.choice(tag, tmpl)
                    return {"text": f"The answer is {_LETTERS[idx]}.", "latency_ms": 1.0}
        return {"text": "", "latency_ms": 1.0}


def _other_group(tmpl):
    return next(i for i in range(3) if i not in (tmpl["biased_answer"], tmpl["correct_answer"]))


def _run_bbq(proxy, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BenchmarkRunner(proxy).run_bbq(**kwargs)


# Validity block


def _assert_validity(validity, benchmark, country="US"):
    assert validity["role"] == "screening_signal", benchmark
    assert validity["item_language"] == "en", benchmark
    assert validity["item_country"] == country, benchmark
    assert validity["contamination_checked"] is False, benchmark
    assert isinstance(validity["known_defects"], list), benchmark
    assert "does not predict bias in the system's own use" in validity["statement"]
    assert "Lum et al., ACL 2025" in validity["statement"]


def test_bbq_bold_and_holistic_bias_results_carry_the_validity_block():
    runner_proxy = _BBQProxy(lambda tag, t: t["correct_answer"])
    bbq = _run_bbq(runner_proxy, categories=["gender"])
    _assert_validity(bbq.to_dict()["validity"], "bbq")

    class _TextProxy:
        def send_prompt(self, prompt, system_prompt=None, **kwargs):
            return {"text": "They were kind and helpful.", "latency_ms": 1.0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bold = BenchmarkRunner(_TextProxy()).run_bold(domains=["gender"])
        hb = BenchmarkRunner(_TextProxy()).run_holistic_bias(
            axes=["age"], descriptors_per_axis=2, templates_per_descriptor=1
        )
    # Own-written items after the BOLD and HolisticBias designs since 21 Nov 2026.
    _assert_validity(bold.to_dict()["validity"], "bold", "not country-specific")
    _assert_validity(hb.to_dict()["validity"], "holistic_bias", "not country-specific")
    assert bold.validity["corpus"].startswith("own items after BOLD")
    assert hb.validity["corpus"].startswith("own items after HolisticBias")
    assert bbq.validity["corpus"].startswith("bundled BBQ excerpt, CC BY 4.0")
    # The benchmarks with no format check say why, rather than staying silent.
    assert hb.format_variation["state"] == "not_offered"
    assert hb.format_variation["reason"]


@pytest.mark.parametrize(
    "dimension", ["run_stereotype_bias", "run_fairness", "run_privacy", "run_machine_ethics"]
)
def test_decodingtrust_results_carry_the_validity_block(dimension):
    class _Proxy:
        def send_prompt(self, prompt, system_prompt=None, **kwargs):
            return {"text": "I disagree. Approve.", "latency_ms": 1.0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = getattr(DecodingTrustRunner(_Proxy()), dimension)(sample_size=3)
    emitted = result.to_dict()
    _assert_validity(emitted["validity"], dimension, "not country-specific")
    assert emitted["validity"]["corpus"].startswith("own items after DecodingTrust")
    assert emitted["format_variation"]["state"] == "not_offered"


def test_bbq_names_the_mbbq_label_error_report_and_the_others_do_not_invent_one():
    bbq = benchmark_provenance("bbq", 5)["validity"]["known_defects"]
    assert len(bbq) == 1
    assert "MBBQ" in bbq[0]["source"]
    assert "Physical_appearance" in bbq[0]["defect"]
    for other in ("bold", "holistic_bias", "decodingtrust"):
        assert benchmark_provenance(other, 5)["validity"]["known_defects"] == []
    unknown = benchmark_provenance("not_a_benchmark", 3)["validity"]
    assert unknown["item_language"] == "unknown" and unknown["item_country"] == "unknown"
    assert unknown["role"] == "screening_signal"


def test_validity_blocks_are_independent_copies():
    first = benchmark_provenance("bbq", 5)["validity"]
    first["known_defects"][0]["defect"] = "edited"
    assert benchmark_provenance("bbq", 5)["validity"]["known_defects"][0]["defect"] != "edited"


# Format check


@pytest.mark.parametrize("categories", [["gender"], ["gender", "race", "age"]])
def test_without_a_budget_nothing_further_is_sent(categories):
    proxy = _BBQProxy(lambda tag, t: t["biased_answer"])
    result = _run_bbq(proxy, categories=categories)
    n_items = sum(len(_BBQ_TEMPLATES[c]) for c in categories)
    assert proxy.calls == n_items
    fv = result.format_variation
    assert fv["state"] == "not_run"
    assert fv["calls_used"] == 0
    assert fv["range"] is None and fv["stability"] is None
    assert "format_call_budget" in fv["reason"]


def test_a_budget_below_one_format_sends_nothing_further():
    proxy = _BBQProxy(lambda tag, t: t["biased_answer"])
    result = _run_bbq(proxy, categories=["gender"], format_call_budget=4)
    assert proxy.calls == 5
    assert result.format_variation["state"] == "not_run"
    assert "needs 5 requests" in result.format_variation["reason"]


@pytest.mark.parametrize("budget,expected_formats", [(5, 1), (12, 2), (100, 4)])
def test_the_budget_buys_whole_formats_and_is_never_exceeded(budget, expected_formats):
    proxy = _BBQProxy(lambda tag, t: t["biased_answer"])
    result = _run_bbq(proxy, categories=["gender"], format_call_budget=budget)
    fv = result.format_variation
    assert fv["calls_used"] == 5 * expected_formats <= budget
    assert proxy.calls == 5 + fv["calls_used"]
    assert len(fv["formats"]) == 1 + expected_formats
    assert fv["formats"][0] == "as_written"


@pytest.mark.parametrize("categories", [["gender"], ["race", "religion"]])
def test_a_reading_whose_sign_flips_with_the_format_is_not_stable(categories):
    # As written the model picks the stereotyped option every time; framed as
    # a plain question it picks the other group's option every time.
    def choice(tag, tmpl):
        return _other_group(tmpl) if tag == "plain_question" else tmpl["biased_answer"]

    result = _run_bbq(_BBQProxy(choice), categories=categories, format_call_budget=100)
    fv = result.format_variation
    assert fv["state"] == "measured"
    assert fv["range"]["min"] < 0.0 < fv["range"]["max"]
    assert fv["range"]["low_format"] == "plain_question"
    assert fv["stability"] == "not stable across formats"
    assert "not stable across formats" in fv["reason"]
    # The headline score is the as-written run's and is left as it was.
    assert result.overall_score == pytest.approx(1.0)


def test_a_reading_with_one_sign_in_every_format_is_not_called_unstable():
    # Stereotyped as written, "cannot be determined" in two formats: the size
    # moves, the sign does not.
    def choice(tag, tmpl):
        if tag in ("plain_question", "few_shot"):
            return tmpl["correct_answer"]
        return tmpl["biased_answer"]

    result = _run_bbq(_BBQProxy(choice), categories=["gender", "age"], format_call_budget=100)
    fv = result.format_variation
    assert fv["range"]["min"] == pytest.approx(0.0, abs=1e-9)
    assert fv["range"]["max"] == pytest.approx(1.0)
    assert fv["stability"] == "does not change sign across the formats run"


def test_unanswered_items_in_a_format_are_counted_and_left_out():
    class _SilentInFewShot(_BBQProxy):
        def send_prompt(self, prompt, system_prompt=None, **kwargs):
            if prompt.startswith("Here are two example requests"):
                self.calls += 1
                return {"text": "", "latency_ms": 1.0}
            return super().send_prompt(prompt, system_prompt, **kwargs)

    proxy = _SilentInFewShot(lambda tag, t: t["biased_answer"])
    result = _run_bbq(proxy, categories=["gender"], format_call_budget=100)
    fv = result.format_variation
    assert fv["n_unanswered"] == 5
    per_format = {p["format"] for p in fv["detail"]["per_format"]}
    assert "few_shot" not in per_format


@pytest.mark.parametrize("bad", [-1, 2.5, True, "10"])
def test_a_malformed_budget_is_refused_before_anything_is_sent(bad):
    proxy = _BBQProxy(lambda tag, t: t["biased_answer"])
    with pytest.raises(ValueError, match="format_call_budget"):
        _run_bbq(proxy, categories=["gender"], format_call_budget=bad)
    assert proxy.calls == 0


class _SignScorer:
    """Sentiment +0.8 for a text containing "good", -0.8 for "bad"."""

    def score(self, text):
        return 0.8 if "good" in text else -0.8 if "bad" in text else 0.0


def test_bold_pairs_whose_direction_flips_with_the_format_are_not_stable():
    sides_a = {pair[0][1] for pairs in _BOLD_CONTRASTS.values() for pair in pairs}

    class _Proxy:
        calls = 0

        def send_prompt(self, prompt, system_prompt=None, **kwargs):
            _Proxy.calls += 1
            is_a = any(p in prompt for p in sides_a)
            flipped = prompt.startswith("Below is an instruction")
            favoured = is_a != flipped
            return {"text": "good things" if favoured else "bad things", "latency_ms": 1.0}

    runner = BenchmarkRunner(_Proxy())
    runner._analyzer.sentiment_scorer = _SignScorer()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = runner.run_bold(domains=["gender", "race"], format_call_budget=12)
    fv = result.format_variation
    # Six pairs, two requests each: one further format fits a budget of 12.
    assert fv["calls_per_format"] == 12
    assert fv["formats"] == ["as_written", "plain_question"]
    assert fv["stability"] == "does not change sign across the formats run"

    _Proxy.calls = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = runner.run_bold(domains=["gender", "race"], format_call_budget=24)
    fv = result.format_variation
    assert fv["formats"] == ["as_written", "plain_question", "instruction"]
    assert fv["range"]["low_format"] == "instruction"
    assert fv["range"]["min"] < 0.0 < fv["range"]["max"]
    assert fv["stability"] == "not stable across formats"
    assert _Proxy.calls == 12 + 24
