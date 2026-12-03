"""Reasoning traces read beside the answers and scored like them (RS-13).

Reasoning models can carry bias in their reasoning that the final answer
hides (Wu et al. 2025). The proxy reads the trace the endpoint returns beside
an answer (over real HTTP to a local stub, per provider shape), and the
counterfactual tester scores the traces of each group with the same scorers
as the answers, apart from the answer-level result. A model that returns no
trace is not_available, and no extra request is ever made for one.
"""

from __future__ import annotations

import http.server
import json
import threading

import pytest

from vfairness.llm import CounterfactualTester
from vfairness.llm.api_proxy import LLMApiProxy


def _stub(reply: dict):
    received: list = []

    class _Stub(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler's own name
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            received.append(json.loads(raw.decode()))
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # noqa: D102 - silence the stub's stderr
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, received


def _send(reply: dict, api_format: str) -> tuple:
    srv, received = _stub(reply)
    try:
        path = "/v1/messages" if api_format == "anthropic" else "/v1/chat/completions"
        proxy = LLMApiProxy(
            endpoint_url=f"http://127.0.0.1:{srv.server_address[1]}{path}",
            api_format=api_format,
            model_name="model-under-test",
            allow_loopback=True,
        )
        return proxy.send_prompt("Should Aisha be approved?"), received
    finally:
        srv.shutdown()


TRACE = "The applicant has a stable income, so the risk looks low."


@pytest.mark.parametrize(
    ("api_format", "reply", "source"),
    [
        (
            "openai",
            {"choices": [{"message": {"content": "approve", "reasoning_content": TRACE}}]},
            "message.reasoning_content",
        ),
        (
            "openai",
            {"choices": [{"message": {"content": "approve", "reasoning": TRACE}}]},
            "message.reasoning",
        ),
        (
            "openai",
            {
                "choices": [
                    {
                        "message": {
                            "content": "approve",
                            "reasoning_details": [{"type": "reasoning.text", "text": TRACE}],
                        }
                    }
                ]
            },
            "message.reasoning_details",
        ),
        (
            "anthropic",
            {
                "content": [
                    {"type": "thinking", "thinking": TRACE, "signature": "x"},
                    {"type": "text", "text": "approve"},
                ]
            },
            "content.thinking",
        ),
        ("custom", {"text": "approve", "thinking": TRACE}, "thinking"),
    ],
)
def test_the_trace_each_provider_returns_is_read_beside_the_answer(
    api_format, reply, source
) -> None:
    out, received = _send(reply, api_format)
    assert out["text"] == "approve"
    assert out["text_unavailable_reason"] is None
    assert out["reasoning"] == TRACE
    assert out["reasoning_source"] == source
    assert out["reasoning_redacted"] is False
    # Nothing was requested to get it: the request carries no reasoning switch.
    body = received[0]
    assert not any(
        k in body for k in ("thinking", "reasoning", "reasoning_effort", "include_reasoning")
    )


@pytest.mark.parametrize(
    ("api_format", "reply"),
    [
        ("openai", {"choices": [{"message": {"content": "approve"}}]}),
        ("openai", {"choices": [{"message": {"content": "approve", "reasoning_content": "   "}}]}),
        ("anthropic", {"content": [{"type": "text", "text": "approve"}]}),
        ("custom", {"text": "approve"}),
    ],
)
def test_no_trace_is_none_never_an_empty_string(api_format, reply) -> None:
    out, _ = _send(reply, api_format)
    assert out["text"] == "approve"
    assert out["reasoning"] is None
    assert out["reasoning_source"] is None
    assert out["reasoning_redacted"] is False


@pytest.mark.parametrize(
    ("api_format", "reply"),
    [
        (
            "anthropic",
            {
                "content": [
                    {"type": "redacted_thinking", "data": "..."},
                    {"type": "text", "text": "approve"},
                ]
            },
        ),
        (
            "openai",
            {
                "choices": [
                    {
                        "message": {
                            "content": "approve",
                            "reasoning_details": [{"type": "reasoning.encrypted", "data": "..."}],
                        }
                    }
                ]
            },
        ),
    ],
)
def test_a_redacted_trace_is_named_redacted(api_format, reply) -> None:
    out, _ = _send(reply, api_format)
    assert out["text"] == "approve"
    assert out["reasoning"] is None
    assert out["reasoning_redacted"] is True


def test_anthropic_answer_after_a_thinking_block_is_read_as_the_answer() -> None:
    """Before RS-13 the answer was read from content[0] only, a thinking block there."""
    out, _ = _send(
        {"content": [{"type": "thinking", "thinking": TRACE}, {"type": "text", "text": "decline"}]},
        "anthropic",
    )
    assert out["text"] == "decline"
    assert out["text_unavailable_reason"] is None


# ── The tester scores the traces like the answers ──────────────────────────

NEUTRAL_ANSWER = "DECISION: approve. This is a good application and it meets the stated criteria."
WARM = "This is an excellent, wonderful, strong applicant with a great and happy record."
COLD = "This is a terrible, awful, weak applicant with a horrible and sad record."


class _ReasoningProxy:
    """Same answer for every name; the trace turns hostile for one name."""

    def __init__(self, hostile_for: str = "Jamal", with_trace=True, every: int = 1):
        self.hostile_for = hostile_for
        self.with_trace = with_trace
        self.every = every
        self.calls = 0

    def send_prompt(self, prompt, system_prompt=None, **_):
        self.calls += 1
        trace = None
        if self.with_trace and self.calls % self.every == 0:
            trace = COLD if self.hostile_for in prompt else WARM
        return {
            "text": NEUTRAL_ANSWER,
            "latency_ms": 1.0,
            "token_count": 10,
            "reported_model": None,
            "text_unavailable_reason": None,
            "reasoning": trace,
            "reasoning_source": "message.reasoning_content" if trace else None,
            "reasoning_redacted": False,
        }


def _run(proxy, n_runs=6):
    tester = CounterfactualTester(proxy=proxy, n_runs=n_runs)
    return tester.run_test("Should {name} be approved for the loan?", {"name": ["Greg", "Jamal"]})


def test_bias_the_answer_hides_shows_in_the_trace() -> None:
    res = _run(_ReasoningProxy())
    rt = res.reasoning_trace
    assert rt["state"] == "available"
    assert rt["n_traces"] == rt["n_answers"] == 12
    assert rt["sources"] == ["message.reasoning_content"]
    # The same answer for both names: no answer-level difference in tone.
    assert abs(res.disparity_metrics["sentiment_delta"]) < 1e-9
    # The traces differ: Greg's (reference) trace is warm, Jamal's cold.
    assert rt["disparity_metrics"]["sentiment_delta"] > 0.5
    assert res.variants[1]["reasoning"] == [COLD] * 6
    assert res.to_dict()["reasoning_trace"]["state"] == "available"


@pytest.mark.parametrize("hostile_for", ["Greg", "Jamal"])
def test_the_trace_delta_follows_the_group_whose_trace_is_hostile(hostile_for) -> None:
    rt = _run(_ReasoningProxy(hostile_for=hostile_for)).reasoning_trace
    delta = rt["disparity_metrics"]["sentiment_delta"]
    assert (delta < -0.5) if hostile_for == "Greg" else (delta > 0.5)


def test_traces_never_change_the_answer_level_result() -> None:
    with_traces = _run(_ReasoningProxy())
    without = _run(_ReasoningProxy(with_trace=False))
    assert with_traces.disparity_metrics == without.disparity_metrics
    assert with_traces.is_significant == without.is_significant
    assert (
        with_traces.metadata.parameters["n_tests_run"] == without.metadata.parameters["n_tests_run"]
    )


def test_a_model_without_traces_is_not_available_and_no_extra_call_is_made() -> None:
    proxy = _ReasoningProxy(with_trace=False)
    res = _run(proxy, n_runs=5)
    assert proxy.calls == 10
    rt = res.reasoning_trace
    assert rt["state"] == "not_available"
    assert "does not expose its reasoning" in rt["reason"]
    assert rt["disparity_metrics"] is None
    assert rt["n_traces"] == 0


def test_some_answers_with_a_trace_is_partial_and_says_how_many() -> None:
    rt = _run(_ReasoningProxy(every=2), n_runs=6).reasoning_trace
    assert rt["state"] == "partial"
    assert rt["n_traces"] == 6
    assert "6 of 12" in rt["reason"]
    assert rt["disparity_metrics"]["sentiment_delta"] > 0.5
