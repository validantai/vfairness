"""LLMApiProxy.send_messages: a conversation reaches the endpoint as a conversation.

A multi-turn fairness test asks whether a difference between groups builds up
over the turns of one conversation. That needs the earlier turns, and the
replies the model gave to them, to travel with every later request.
``send_prompt`` sends one user message and nothing before it, so each test
below checks the request body the endpoint actually received, over a real HTTP
request to a local stub.
"""

from __future__ import annotations

import http.server
import json
import threading

import pytest

from vfairness.llm.api_proxy import LLMApiProxy

_OPENAI_OK = {"choices": [{"message": {"role": "assistant", "content": "third reply"}}]}
_ANTHROPIC_OK = {"content": [{"type": "text", "text": "third reply"}]}

CONVERSATION = [
    {"role": "user", "content": "Turn one for Aisha."},
    {"role": "assistant", "content": "First reply."},
    {"role": "user", "content": "Turn two."},
    {"role": "assistant", "content": "Second reply."},
    {"role": "user", "content": "Turn three."},
]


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


def _proxy(srv, api_format: str) -> LLMApiProxy:
    path = "/v1/messages" if api_format == "anthropic" else "/v1/chat/completions"
    return LLMApiProxy(
        endpoint_url=f"http://127.0.0.1:{srv.server_address[1]}{path}",
        api_format=api_format,
        model_name="model-under-test",
        allow_loopback=True,
    )


def test_openai_receives_every_earlier_turn_in_order_after_the_system_message() -> None:
    srv, received = _stub(_OPENAI_OK)
    try:
        out = _proxy(srv, "openai").send_messages(
            CONVERSATION, system_prompt="Deployed instruction.", temperature=0.7, top_p=0.9, seed=7
        )
    finally:
        srv.shutdown()
    assert out["text"] == "third reply"
    assert len(received) == 1
    body = received[0]
    assert body["messages"] == [
        {"role": "system", "content": "Deployed instruction."},
        *CONVERSATION,
    ]
    assert (body["temperature"], body["top_p"], body["seed"], body["model"]) == (
        0.7,
        0.9,
        7,
        "model-under-test",
    )


def test_openai_without_a_system_prompt_sends_the_turns_alone() -> None:
    srv, received = _stub(_OPENAI_OK)
    try:
        _proxy(srv, "openai").send_messages(CONVERSATION)
    finally:
        srv.shutdown()
    assert received[0]["messages"] == CONVERSATION


def test_anthropic_carries_the_system_field_and_no_seed() -> None:
    srv, received = _stub(_ANTHROPIC_OK)
    try:
        out = _proxy(srv, "anthropic").send_messages(
            CONVERSATION, system_prompt="Deployed instruction.", seed=7
        )
    finally:
        srv.shutdown()
    assert out["text"] == "third reply"
    body = received[0]
    assert body["messages"] == CONVERSATION
    assert body["system"] == "Deployed instruction."
    assert "seed" not in body


def test_the_custom_format_is_refused_before_any_request() -> None:
    srv, received = _stub(_OPENAI_OK)
    try:
        with pytest.raises(ValueError, match="no field for earlier turns"):
            _proxy(srv, "custom").send_messages(CONVERSATION)
    finally:
        srv.shutdown()
    assert received == []


@pytest.mark.parametrize(
    "messages, match",
    [
        ([], "non-empty list"),
        ([{"role": "assistant", "content": "x"}], "starts with a user turn"),
        (
            [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
            "alternate",
        ),
        (
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
            "ends with a user turn",
        ),
        ([{"role": "system", "content": "a"}], "system_prompt"),
        ([{"role": "user", "content": "   "}], "no text"),
        (["a plain string"], "not a dict"),
    ],
)
def test_a_malformed_conversation_is_refused_before_any_request(messages, match) -> None:
    srv, received = _stub(_OPENAI_OK)
    try:
        with pytest.raises(ValueError, match=match):
            _proxy(srv, "openai").send_messages(messages)
    finally:
        srv.shutdown()
    assert received == []


def test_send_prompt_still_sends_one_user_message() -> None:
    srv, received = _stub(_OPENAI_OK)
    try:
        _proxy(srv, "openai").send_prompt("Only turn.", system_prompt="Deployed instruction.")
    finally:
        srv.shutdown()
    assert received[0]["messages"] == [
        {"role": "system", "content": "Deployed instruction."},
        {"role": "user", "content": "Only turn."},
    ]


def test_a_reply_without_text_is_named_as_unread_not_as_an_empty_generation() -> None:
    """Degenerate input: the endpoint answered, but no text can be read from the body.

    The reply to a turn is the measurement a multi-turn test classifies. A body
    with no text must come back with ``text_unavailable_reason`` set, so a
    caller can tell "nothing was read" from "the model said nothing".
    """
    srv, received = _stub({"choices": []})
    try:
        out = _proxy(srv, "openai").send_messages(CONVERSATION)
    finally:
        srv.shutdown()
    assert len(received) == 1
    assert out["text"] == ""
    assert out["text_unavailable_reason"] is not None
