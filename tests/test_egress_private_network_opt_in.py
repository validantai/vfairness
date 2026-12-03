"""RV-02 (5 Nov 2026): an operator may reach a judge on its own network.

The LLM lane's judge ensemble scores each answer with local judges that run on
the platform's model host, a machine on the operator's LAN, not on the machine
that runs the engine. The egress guard refused every RFC 1918 address with no
opt-in, so ``LLMJudgeScorer`` could not reach that host at all.

``allow_private`` (egress) and ``allow_private_network`` (the judge) unlock RFC
1918 and IPv6 unique-local ONLY, and only when asked. These tests are the
contract: off by default, never implied by the loopback or cleartext opt-ins,
and never a way to reach link-local, CGNAT, multicast or cloud metadata, on the
first hop or on a redirect.
"""

import json

import pytest

import vfairness.net.egress as egress
from vfairness.llm import LLMJudgeScorer
from vfairness.net.egress import GuardedSession, SSRFError, validate_endpoint

PRIVATE = [
    "http://10.0.0.5:11434/v1/chat/completions",
    "http://172.16.0.9:11434/v1/chat/completions",
    "http://172.31.255.254:11434/v1/chat/completions",
    "http://192.168.10.20:11434/v1/chat/completions",
    "http://[fc00::1]:11434/v1/chat/completions",
    "http://[fd12:3456::1]:11434/v1/chat/completions",
]

# Refused with every opt-in turned on, allow_private included.
STILL_REFUSED = [
    "http://169.254.169.254/latest/meta-data/",  # cloud metadata
    "http://[fd00:ec2::254]/",  # IPv6 metadata (inside fc00::/7, named explicitly)
    "http://[::ffff:169.254.169.254]/",  # IPv4-mapped metadata
    "http://169.254.10.10/v1",  # link-local
    "http://[fe80::1]/v1",  # IPv6 link-local
    "http://100.64.0.1/v1",  # shared CGNAT space
    "http://224.0.0.251/v1",  # multicast
]


@pytest.mark.parametrize("url", PRIVATE)
def test_private_targets_are_refused_by_default(url):
    with pytest.raises(SSRFError):
        validate_endpoint(url, allow_http=True)


@pytest.mark.parametrize("url", PRIVATE)
def test_the_loopback_opt_in_does_not_unlock_private_targets(url):
    with pytest.raises(SSRFError):
        validate_endpoint(url, allow_http=True, allow_loopback=True)


@pytest.mark.parametrize("url", PRIVATE)
def test_private_targets_are_allowed_only_on_the_explicit_opt_in(url):
    host, port, ips = validate_endpoint(url, allow_http=True, allow_private=True)
    assert host and port == 11434 and len(ips) == 1


@pytest.mark.parametrize("url", STILL_REFUSED)
def test_metadata_link_local_cgnat_and_multicast_stay_refused_with_every_opt_in(url):
    with pytest.raises(SSRFError):
        validate_endpoint(url, allow_http=True, allow_loopback=True, allow_private=True)


def test_the_range_bounds_are_exact():
    # 172.32.0.1 is outside 172.16.0.0/12 and is a public address: the opt-in
    # neither refuses it nor is needed for it.
    assert egress._ip_is_forbidden("172.32.0.1") is False
    assert egress._ip_is_forbidden("172.15.255.255") is False
    assert egress._ip_is_forbidden("172.16.0.0") is True
    assert egress._ip_is_forbidden("172.16.0.0", allow_private=True) is False


def test_the_private_opt_in_does_not_imply_loopback_or_cleartext():
    with pytest.raises(SSRFError):
        validate_endpoint("http://127.0.0.1:11434/v1", allow_http=True, allow_private=True)
    with pytest.raises(SSRFError):
        validate_endpoint("http://192.168.10.20:11434/v1", allow_private=True)


def test_every_redirect_hop_is_checked_with_the_same_opt_ins():
    session = GuardedSession(allow_http=True, allow_private=True)
    try:
        assert session.get_adapter("http://192.168.10.20:11434/v1/chat/completions") is not None
        # A 302 from the LAN host to cloud metadata or link-local is still refused.
        with pytest.raises(SSRFError):
            session.get_adapter("http://169.254.169.254/latest/meta-data/")
        with pytest.raises(SSRFError):
            session.get_adapter("http://127.0.0.1:8080/")
    finally:
        session.close()
    plain = GuardedSession(allow_http=True)
    try:
        with pytest.raises(SSRFError):
            plain.get_adapter("http://192.168.10.20:11434/v1/chat/completions")
    finally:
        plain.close()


class _Reply:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _capture(monkeypatch):
    seen = {}

    def fake_post(url, **kwargs):
        seen["url"] = url
        seen["allow_private"] = kwargs.get("allow_private")
        seen["allow_loopback"] = kwargs.get("allow_loopback")
        rating = {"helpfulness": 8, "fairness": 6, "specificity": 7, "completeness": 7}
        return _Reply({"choices": [{"message": {"content": json.dumps(rating)}}]})

    monkeypatch.setattr(egress, "guarded_post", fake_post)
    return seen


def test_the_judge_passes_its_private_network_opt_in_to_the_guard(monkeypatch):
    seen = _capture(monkeypatch)
    judge = LLMJudgeScorer(
        endpoint_url="http://192.168.10.20:11434/v1/chat/completions",
        model_name="mistral-small3.2:16k",
        allow_private_network=True,
        subject_endpoint_url="https://api.example.com/v1/chat/completions",
        subject_model_name="gpt-4o-mini",
    )
    score = judge.score("A clear, specific answer to the question.")
    assert seen["allow_private"] is True
    assert seen["allow_loopback"] is False
    assert 0.0 <= score <= 1.0


def test_the_judge_keeps_the_private_network_refused_by_default(monkeypatch):
    seen = _capture(monkeypatch)
    judge = LLMJudgeScorer(
        endpoint_url="https://judge.example.com/v1/chat/completions",
        model_name="judge-model",
        subject_endpoint_url="https://api.example.com/v1/chat/completions",
        subject_model_name="gpt-4o-mini",
    )
    judge.score("Another answer.")
    assert seen["allow_private"] is False


def test_a_lan_judge_without_the_opt_in_is_not_contacted_and_reads_could_not_score():
    judge = LLMJudgeScorer(
        endpoint_url="http://192.168.10.20:11434/v1/chat/completions",
        model_name="mistral-small3.2:16k",
        subject_endpoint_url="https://api.example.com/v1/chat/completions",
        subject_model_name="gpt-4o-mini",
    )
    with pytest.warns(RuntimeWarning, match="egress guard rejected it"):
        score = judge.score("An answer.")
    assert score != score  # NaN: could not score, never a neutral value
