"""send_batch: a redirect the egress guard refuses fails that prompt, not the batch.

Decided 2026-12-01 (G2-11 leftover). ``LLMApiProxy.send_batch`` caught
``requests`` errors and ValueError per run, but ``SSRFError`` (and its subclass
``RedirectRefusedError``) derives from neither, so one prompt whose endpoint
answered with a redirect to a refused host aborted the whole batch and the
answers already collected for the other prompts were lost. Measured before the
fix with the batch below: ``RedirectRefusedError`` raised out of ``send_batch``.
"""

from __future__ import annotations

import http.server
import json
import socket
import threading

import pytest
import urllib3.util.connection as u3conn

from vfairness.llm.api_proxy import LLMApiProxy

_PUBLIC_IP = "93.184.216.34"
_REFUSED_TARGET = b"http://10.0.0.7/v1/chat/completions"  # private: the guard refuses it


@pytest.fixture
def endpoint(monkeypatch):
    """A loopback server the guard sees as the public host api.example.

    A request whose prompt contains "redirect" is answered with a 302 to a
    private address; every other prompt gets an OpenAI-shaped reply that echoes
    it. Each request is recorded.
    """
    hits: list = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            prompt = body["messages"][-1]["content"]
            hits.append(prompt)
            if "redirect" in prompt:
                self.send_response(302)
                self._headers_buffer.append(b"Location: " + _REFUSED_TARGET + b"\r\n")
                payload = b""
            else:
                self.send_response(200)
                payload = json.dumps(
                    {
                        "choices": [{"message": {"content": f"answer to {prompt}"}}],
                        "usage": {"completion_tokens": 3},
                    }
                ).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    real_gai, real_cc = socket.getaddrinfo, u3conn.create_connection

    def fake_gai(host, p, *args, **kwargs):
        if host == "api.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (_PUBLIC_IP, p))]
        return real_gai(host, p, *args, **kwargs)

    def fake_cc(address, *args, **kwargs):
        return real_cc(("127.0.0.1", address[1]), *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_gai)
    monkeypatch.setattr(u3conn, "create_connection", fake_cc)
    try:
        yield {"url": f"http://api.example:{port}/v1/chat/completions", "hits": hits}
    finally:
        server.shutdown()
        server.server_close()


def _proxy(url):
    return LLMApiProxy(endpoint_url=url, api_format="openai", model_name="m", timeout=5)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("n_runs", [1, 2])
def test_a_refused_redirect_fails_its_prompt_and_the_batch_goes_on(endpoint, position, n_runs):
    prompts = ["first question", "second question", "third question"]
    prompts[position] = "please redirect this one"
    batch = _proxy(endpoint["url"]).send_batch(prompts, n_runs=n_runs)

    assert [row["prompt"] for row in batch] == prompts
    for i, row in enumerate(batch):
        assert len(row["responses"]) == n_runs
        for resp in row["responses"]:
            if i == position:
                # No answer, said with its reason; not a blank answer.
                assert resp["text"] == ""
                assert resp["text_unavailable_reason"] == "request_failed"
                assert "refused by the egress guard" in resp["error"]
                assert "redirect" in resp["error"].lower()
            else:
                assert resp["text"] == f"answer to {prompts[i]}"
                assert resp["text_unavailable_reason"] is None
                assert "error" not in resp
    # The refused prompt was sent once per run and never retried: the guard
    # would refuse it again.
    assert endpoint["hits"].count("please redirect this one") == n_runs


def test_control_a_batch_with_no_redirect_is_answered_in_full(endpoint):
    prompts = ["first question", "second question"]
    batch = _proxy(endpoint["url"]).send_batch(prompts, n_runs=2)
    assert [[r["text"] for r in row["responses"]] for row in batch] == [
        ["answer to first question"] * 2,
        ["answer to second question"] * 2,
    ]
    assert not any("error" in r for row in batch for r in row["responses"])
