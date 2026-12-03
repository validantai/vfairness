"""The Pulse endpoint probe may reach a model on the operator's own network.

``LLMApiProxy`` has refused every RFC 1918 address since the egress guard was
added to it (7 Aug 2026), with no opt-in, so a Pulse live-endpoint run against a
model the operator hosts on its own network could not run at all: it returned a
Disclaimer saying the endpoint client could not be built. The judge scorer got
the opt-in on 5 Nov 2026 (RV-02, ``allow_private_network``); the proxy and the
Pulse probe get the same one here.

The contract: off by default, never implied by ``allow_loopback``, never a way
to reach loopback, link-local or cloud metadata, on the first hop or on a
redirect, and the probe passes it through only when its caller sets it.
"""

import pytest

import vfairness.llm as vllm
from vfairness.llm import LLMApiProxy
from vfairness.net.egress import SSRFError
from vfairness.operations.pulse.llm_probe import llm_probe_pulse

LAN = "http://192.168.10.20:11434/v1/chat/completions"


def test_a_lan_endpoint_is_refused_by_default():
    with pytest.raises(ValueError, match="egress guard"):
        LLMApiProxy(endpoint_url=LAN, api_format="openai")


def test_the_loopback_opt_in_does_not_unlock_a_lan_endpoint():
    with pytest.raises(ValueError, match="egress guard"):
        LLMApiProxy(endpoint_url=LAN, api_format="openai", allow_loopback=True)


def test_a_lan_endpoint_is_built_on_the_explicit_opt_in():
    proxy = LLMApiProxy(endpoint_url=LAN, api_format="openai", allow_private_network=True)
    assert proxy._vetted_host == "192.168.10.20"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434/v1/chat/completions",  # loopback needs allow_loopback
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata
        "http://169.254.10.10/v1",  # link-local
        "http://100.64.0.1/v1",  # CGNAT
    ],
)
def test_the_private_opt_in_unlocks_nothing_else(url):
    with pytest.raises(ValueError, match="egress guard"):
        LLMApiProxy(endpoint_url=url, api_format="openai", allow_private_network=True)


def test_every_redirect_hop_keeps_the_same_opt_in():
    proxy = LLMApiProxy(endpoint_url=LAN, api_format="openai", allow_private_network=True)
    session = proxy._session
    assert session.get_adapter(LAN) is not None
    with pytest.raises(SSRFError):
        session.get_adapter("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(SSRFError):
        session.get_adapter("http://127.0.0.1:8080/")


def test_without_the_opt_in_a_redirect_to_the_lan_is_refused():
    # A public endpoint (an address literal, so no lookup is made) must not be
    # able to hand the client on to a LAN host with a 3xx.
    proxy = LLMApiProxy(endpoint_url="http://8.8.8.8/v1/chat/completions", api_format="openai")
    with pytest.raises(SSRFError):
        proxy._session.get_adapter(LAN)


class _RecordedError(Exception):
    pass


def _probe_build_kwargs(monkeypatch, **cfg):
    """Run the Pulse probe up to the point it builds its endpoint client and
    return the keyword arguments it built it with."""
    seen = {}

    class _Recording(LLMApiProxy):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)
            raise _RecordedError("built")

    monkeypatch.setattr(vllm, "LLMApiProxy", _Recording)
    out = llm_probe_pulse({"endpoint_url": LAN, "api_format": "openai", "model_name": "m", **cfg})
    return seen, out


def test_the_probe_passes_the_operator_opt_in_to_the_client(monkeypatch):
    seen, out = _probe_build_kwargs(monkeypatch, allow_private_network=True)
    assert seen["allow_private_network"] is True
    assert seen["allow_loopback"] is False
    # The client was built (the recording stub stops it right after), so the
    # reason is the stub's, not an egress refusal.
    assert "egress guard" not in out["data"]["assurance"]["oneLineVerdict"]


def test_without_the_opt_in_the_probe_reads_a_disclaimer_naming_the_guard(monkeypatch):
    seen, out = _probe_build_kwargs(monkeypatch)
    assert seen["allow_private_network"] is False
    assurance = out["data"]["assurance"]
    assert assurance["overall"] == "Disclaimer"
    assert "egress guard" in assurance["oneLineVerdict"]
    assert "non-public address" in assurance["oneLineVerdict"]
