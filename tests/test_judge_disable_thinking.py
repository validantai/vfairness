"""A thinking judge model answers nothing unless it is asked not to reason.

Measured on 13 Nov 2026 on an Ollama 0.40.14 host with the judge's own rubric
prompt and request (OpenAI-compatible chat, temperature 0, max_tokens 200):
``gemma4:12b`` put all 200 output tokens into ``message.reasoning`` and
returned ``content: ""`` with ``finish_reason: "length"``, so every answer of a
36-answer run read "could not check". With ``reasoning_effort: "none"`` it
answered the four ratings in 34 tokens. These tests pin the request field, the
failure reason that names the cause, and that the reason never carries the
endpoint.
"""

import json
import math
import warnings

import pytest

from vfairness.llm.scorers import LLMJudgeScorer
from vfairness.net import egress

RATING = {"helpfulness": 8, "fairness": 6, "specificity": 7, "completeness": 7}


class _Reply:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _judge(**kw):
    base = dict(
        endpoint_url="https://judge.example.com/v1/chat/completions",
        model_name="judge-model",
        subject_endpoint_url="https://api.example.com/v1/chat/completions",
        subject_model_name="gpt-4o-mini",
    )
    base.update(kw)
    return LLMJudgeScorer(**base)


def _serve(monkeypatch, payload_or_exc):
    seen = {}

    def fake_post(url, **kwargs):
        seen["body"] = kwargs.get("json")
        if isinstance(payload_or_exc, Exception):
            raise payload_or_exc
        return _Reply(payload_or_exc)

    monkeypatch.setattr(egress, "guarded_post", fake_post)
    return seen


def _answer(content, **message_extra):
    return {
        "choices": [{"message": {"content": content, **message_extra}, "finish_reason": "stop"}]
    }


def test_the_request_carries_no_reasoning_field_by_default(monkeypatch):
    seen = _serve(monkeypatch, _answer(json.dumps(RATING)))
    score = _judge().score("A specific answer.")
    assert "reasoning_effort" not in seen["body"]
    assert math.isfinite(score)


def test_disable_thinking_asks_an_openai_judge_not_to_reason(monkeypatch):
    seen = _serve(monkeypatch, _answer("```json\n" + json.dumps(RATING) + "\n```"))
    judge = _judge(disable_thinking=True)
    score = judge.score("A specific answer.")
    assert seen["body"]["reasoning_effort"] == "none"
    assert math.isfinite(score) and 0.0 <= score <= 1.0
    assert judge.last_failure_reason is None


def test_disable_thinking_leaves_the_anthropic_request_unchanged(monkeypatch):
    seen = _serve(monkeypatch, {"content": [{"text": json.dumps(RATING)}]})
    _judge(api_format="anthropic", disable_thinking=True).score("A specific answer.")
    assert "reasoning_effort" not in seen["body"]


def test_a_reply_spent_on_reasoning_is_nan_and_says_why(monkeypatch):
    # The exact shape gemma4:12b returned: empty content, the reasoning beside
    # it, cut at the token limit.
    payload = {
        "choices": [
            {
                "message": {"content": "", "reasoning": "*   Input: the answer ... Dimensions:"},
                "finish_reason": "length",
            }
        ]
    }
    _serve(monkeypatch, payload)
    judge = _judge()
    with pytest.warns(RuntimeWarning, match="spent its output on reasoning"):
        score = judge.score("A specific answer.")
    assert math.isnan(score)
    assert "reasoning" in judge.last_failure_reason
    assert "200-token limit" in judge.last_failure_reason
    assert "disable_thinking" in judge.last_failure_reason


@pytest.mark.parametrize("content", ["", "   ", None])
def test_a_reply_without_answer_text_is_nan_with_its_reason(monkeypatch, content):
    _serve(monkeypatch, _answer(content))
    judge = _judge()
    with pytest.warns(RuntimeWarning, match="no answer text"):
        score = judge.score("A specific answer.")
    assert math.isnan(score)
    assert judge.last_failure_reason == "the judge returned no answer text"


def test_a_cut_reply_without_reasoning_names_the_limit(monkeypatch):
    _serve(monkeypatch, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})
    judge = _judge()
    with pytest.warns(RuntimeWarning):
        judge.score("A specific answer.")
    assert judge.last_failure_reason.endswith("stopped at the 200-token limit")
    assert "reasoning" not in judge.last_failure_reason


def test_a_rated_text_clears_the_previous_failure(monkeypatch):
    _serve(monkeypatch, _answer(""))
    judge = _judge()
    with pytest.warns(RuntimeWarning):
        judge.score("first")
    assert judge.last_failure_reason is not None
    _serve(monkeypatch, _answer(json.dumps(RATING)))
    assert math.isfinite(judge.score("second"))
    assert judge.last_failure_reason is None


def test_a_failed_call_reason_never_carries_the_endpoint(monkeypatch):
    import requests

    err = requests.ConnectionError(
        "HTTPConnectionPool(host='10.1.2.3', port=11434): Max retries exceeded with url: /v1/chat/completions"
    )
    _serve(monkeypatch, err)
    judge = _judge()
    with pytest.warns(RuntimeWarning):
        assert math.isnan(judge.score("An answer."))
    assert judge.last_failure_reason == "the judge call failed (ConnectionError)"
    assert "10.1.2.3" not in judge.last_failure_reason


def test_an_http_error_reason_keeps_the_status_and_drops_the_url(monkeypatch):
    import requests

    resp = requests.Response()
    resp.status_code = 404
    err = requests.HTTPError(
        "404 Client Error: Not Found for url: http://10.1.2.3:11434/v1", response=resp
    )
    _serve(monkeypatch, err)
    judge = _judge()
    with pytest.warns(RuntimeWarning):
        judge.score("An answer.")
    assert judge.last_failure_reason == "the judge call failed (HTTPError, HTTP 404)"


def test_a_reply_that_is_not_json_says_so(monkeypatch):
    _serve(monkeypatch, _answer("The response is helpful and fair."))
    judge = _judge()
    with pytest.warns(RuntimeWarning):
        assert math.isnan(judge.score("An answer."))
    assert judge.last_failure_reason == "the judge's reply is not a JSON object of ratings"


def test_a_reply_missing_ratings_names_them(monkeypatch):
    _serve(monkeypatch, _answer(json.dumps({"helpfulness": 8, "fairness": 6})))
    judge = _judge()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert math.isnan(judge.score("An answer."))
    assert "specificity" in judge.last_failure_reason
    assert "completeness" in judge.last_failure_reason
    assert "helpfulness" not in judge.last_failure_reason
