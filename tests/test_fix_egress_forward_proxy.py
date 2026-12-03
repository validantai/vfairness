"""The egress guard dials what it vetted, never a proxy it was not told to use.

Found while grading ``PinnedIPAdapter.build_connection_pool_key_attributes``
(docs/surface-grading-2026-11-29-new-units-p2-wave2.json) and measured here
before the fix, on harden/p2-wave2 (27352a08), against a loopback forward proxy
that resolves names itself:

* ``GuardedSession`` kept requests' default ``trust_env=True``. With
  HTTP_PROXY or ALL_PROXY in the environment, ``guarded_post`` to
  ``http://front.example`` (vetted: 93.184.216.34) sent
  ``POST http://front.example:<port>/x`` to the proxy, which resolved the name
  to an internal service and returned its reply with status 200. The pin never
  applied: the proxy, not the guard, chose the address (a DNS rebinding path).
* An explicit ``proxies=`` (on the request or on ``Session.proxies``) did the
  same.
* For https the CONNECT went to ``93.184.216.34:<port>``, the vetted IP, and the
  tunnelled TLS was verified against the IP ("IP address mismatch, certificate
  is not valid for '93.184.216.34'"), so it failed closed for every real
  certificate. Through an environment proxy no https request could succeed.
* ``trust_env`` also attached .netrc credentials: with NETRC naming a file with
  ``machine front.example``, the request carried ``Authorization: Basic ...``
  the caller never passed.

Now ``trust_env`` is False, a ``proxies`` mapping that routes anywhere raises
SSRFError unless ``allow_proxy=True``, an allowed https proxy tunnels to the
vetted IP with TLS verified against the hostname, and REQUESTS_CA_BUNDLE /
CURL_CA_BUNDLE are honoured as before.

Nothing leaves the machine: hostnames are answered by a fake resolver, every
urllib3 dial is recorded and sent to a loopback stub, gethostbyname is trapped,
and the proxy is a loopback stub too.
"""

from __future__ import annotations

import datetime
import http.client
import http.server
import select
import socket
import ssl
import threading
from urllib.parse import urlsplit

import numpy as np
import pytest
import requests
import urllib3.util.connection as u3conn

from vfairness.net.egress import GuardedSession, PinnedIPAdapter, SSRFError, guarded_post

_PUBLIC_IP = "93.184.216.34"
_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NETRC",
)
_REPLY = (
    b'{"predictions": [0.25], "choices": [{"message": {"content": "{\\"score\\": 0.5}"}}],'
    b' "content": [{"type": "text", "text": "fine"}]}'
)


def _start(server) -> int:
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    return server.server_address[1]


def _recording_handler(record: list, payload: bytes):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def _serve(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            record.append(
                {
                    "path": self.path,
                    "host": self.headers.get("Host"),
                    "authorization": self.headers.get("Authorization"),
                }
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = _serve  # noqa: N815
        do_POST = _serve  # noqa: N815

        def log_message(self, *args):
            pass

    return Handler


def _write_certs(tmp_path):
    """A throwaway CA and a certificate for front.example signed by it.

    Key identifiers and key usage are set because Python 3.13 verifies with
    VERIFY_X509_STRICT by default, which refuses a leaf without an Authority Key
    Identifier ("Missing Authority Key Identifier"); 3.12 accepted it, so these
    tests passed locally and failed on CI's 3.13 leg.
    """
    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "egress test CA")])
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )
    key = ec.generate_private_key(ec.SECP256R1())
    cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "front.example")]))
        .issuer_name(ca_name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("front.example")]), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    ca_path, cert_path, key_path = tmp_path / "ca.pem", tmp_path / "cert.pem", tmp_path / "key.pem"
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return str(ca_path), str(cert_path), str(key_path)


@pytest.fixture
def net(monkeypatch):
    """An origin, an internal service and a forward proxy, all on loopback.

    The guard resolves front.example to a public address; the PROXY resolves it
    to the internal service. So a reply from "internal" means the proxy chose
    the address, and a reply from "origin" means the vetted IP was dialled.
    """
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    state: dict = {"origin": [], "internal": [], "tls_origin": [], "proxy": [], "dialled": []}
    servers = []
    origin = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _recording_handler(state["origin"], _REPLY)
    )
    internal = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _recording_handler(state["internal"], b'{"from": "internal"}')
    )
    servers += [origin, internal]
    state["origin_port"] = _start(origin)
    state["internal_port"] = _start(internal)

    class Proxy(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_CONNECT(self):  # noqa: N802
            state["proxy"].append({"method": "CONNECT", "target": self.path})
            upstream_port = state.get("tls_port")
            if upstream_port is None:
                self.send_error(502)
                return
            upstream = socket.create_connection(("127.0.0.1", upstream_port))
            self.send_response(200, "Connection established")
            self.end_headers()
            try:
                while True:
                    ready, _, _ = select.select([self.connection, upstream], [], [], 5)
                    if not ready:
                        return
                    for sock in ready:
                        data = sock.recv(65536)
                        if not data:
                            return
                        (upstream if sock is self.connection else self.connection).sendall(data)
            except OSError:
                return
            finally:
                upstream.close()

        def _forward(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            state["proxy"].append({"method": self.command, "target": self.path})
            target = urlsplit(self.path)
            # The proxy resolves the name itself: front.example is internal here.
            port = (
                state["internal_port"]
                if target.hostname == "front.example"
                else state["origin_port"]
            )
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(self.command, target.path or "/", body=body)
            reply = conn.getresponse()
            data = reply.read()
            self.send_response(reply.status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = _forward  # noqa: N815
        do_POST = _forward  # noqa: N815

        def log_message(self, *args):
            pass

    proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    servers.append(proxy)
    state["proxy_url"] = f"http://127.0.0.1:{_start(proxy)}"
    state["http_url"] = f"http://front.example:{state['origin_port']}/x"

    def add_tls(tmp_path):
        ca, cert, key = _write_certs(tmp_path)
        tls = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), _recording_handler(state["tls_origin"], b'{"from": "tls"}')
        )
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(cert, key)
        tls.socket = ctx.wrap_socket(tls.socket, server_side=True)
        servers.append(tls)
        state["tls_port"] = _start(tls)
        state["https_url"] = f"https://front.example:{state['tls_port']}/x"
        state["ca"] = ca

    state["add_tls"] = add_tls
    real_gai, real_cc = socket.getaddrinfo, u3conn.create_connection

    def fake_gai(host, port, *args, **kwargs):
        if host == "front.example":
            return [
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (_PUBLIC_IP, port))
            ]
        if host in ("127.0.0.1", "localhost"):
            return real_gai(host, port, *args, **kwargs)
        raise socket.gaierror(f"test resolver: {host} is not answered (nothing leaves the machine)")

    def fake_cc(address, *args, **kwargs):
        state["dialled"].append(str(address[0]).strip("[]"))
        return real_cc(("127.0.0.1", address[1]), *args, **kwargs)

    def no_gethostbyname(host):
        raise AssertionError(f"gethostbyname({host!r}) would leave the machine")

    monkeypatch.setattr(socket, "getaddrinfo", fake_gai)
    monkeypatch.setattr(socket, "gethostbyname", no_gethostbyname)
    monkeypatch.setattr(u3conn, "create_connection", fake_cc)
    try:
        yield state
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def _proxy_dials(net) -> int:
    """How many dials went to the proxy stub (the only 127.0.0.1 target here)."""
    return sum(1 for ip in net["dialled"] if ip == "127.0.0.1")


# ================================================================ environment


@pytest.mark.parametrize("variable", ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"])
def test_an_environment_proxy_is_not_used_for_plain_http(net, monkeypatch, variable):
    """Measured before the fix: the request line went to the proxy with the
    hostname, and the reply came from the address the PROXY resolved."""
    monkeypatch.setenv(variable, net["proxy_url"])
    r = guarded_post(net["http_url"], allow_http=True, json={}, timeout=5)
    assert r.status_code == 200 and "predictions" in r.json()
    assert net["proxy"] == [] and net["internal"] == []
    assert net["dialled"] == [_PUBLIC_IP]
    assert net["origin"][0]["host"] == f"front.example:{net['origin_port']}"
    # Asking for proxies does not make the environment count either.
    net["dialled"].clear()
    guarded_post(net["http_url"], allow_http=True, allow_proxy=True, json={}, timeout=5)
    assert net["proxy"] == [] and net["dialled"] == [_PUBLIC_IP]


@pytest.mark.parametrize("variable", ["HTTPS_PROXY", "https_proxy", "ALL_PROXY"])
def test_an_environment_proxy_is_not_used_for_https(net, monkeypatch, tmp_path, variable):
    """Measured before the fix: CONNECT to the vetted IP, then TLS verified
    against the IP: "IP address mismatch", so the request failed."""
    net["add_tls"](tmp_path)
    monkeypatch.setenv(variable, net["proxy_url"])
    r = guarded_post(net["https_url"], json={}, timeout=5, verify=net["ca"])
    assert r.json() == {"from": "tls"}
    assert net["proxy"] == []
    assert net["dialled"] == [_PUBLIC_IP]


def test_a_netrc_credential_is_not_attached(net, monkeypatch, tmp_path):
    """Measured before the fix: NETRC naming front.example put
    'Authorization: Basic ...' on a request whose caller passed none."""
    netrc = tmp_path / "netrc"
    netrc.write_text("machine front.example login someone password netrc-secret\n")
    monkeypatch.setenv("NETRC", str(netrc))
    guarded_post(net["http_url"], allow_http=True, json={}, timeout=5)
    assert net["origin"][-1]["authorization"] is None
    # CONTROL: a credential the caller passes still travels.
    guarded_post(
        net["http_url"],
        allow_http=True,
        json={},
        timeout=5,
        headers={"Authorization": "Bearer caller-token"},
    )
    assert net["origin"][-1]["authorization"] == "Bearer caller-token"


def test_the_ca_bundle_variables_are_still_honoured(net, monkeypatch, tmp_path):
    net["add_tls"](tmp_path)
    for variable in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.setenv(variable, net["ca"])
        assert guarded_post(net["https_url"], json={}, timeout=5).json() == {"from": "tls"}
        session = GuardedSession()
        try:
            assert session.get(net["https_url"], timeout=5).json() == {"from": "tls"}
        finally:
            session.close()
        monkeypatch.delenv(variable)
    # REQUESTS_CA_BUNDLE wins over CURL_CA_BUNDLE, as in requests.
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", net["ca"])
    monkeypatch.setenv("CURL_CA_BUNDLE", str(tmp_path / "missing.pem"))
    assert guarded_post(net["https_url"], json={}, timeout=5).json() == {"from": "tls"}
    # An explicit verify is not overridden by the variable.
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(tmp_path / "missing.pem"))
    monkeypatch.delenv("CURL_CA_BUNDLE")
    assert guarded_post(net["https_url"], json={}, timeout=5, verify=net["ca"]).json() == {
        "from": "tls"
    }
    # CONTROL: without a bundle the test CA is not trusted, so verification is real.
    monkeypatch.delenv("REQUESTS_CA_BUNDLE")
    with pytest.raises(requests.exceptions.SSLError):
        guarded_post(net["https_url"], json={}, timeout=5)
    assert net["proxy"] == []


# ================================================================ explicit proxies


def _explicit_proxy_calls(net):
    p = net["proxy_url"]

    def on_session():
        s = GuardedSession(allow_http=True)
        s.proxies = {"http": p}
        try:
            return s.post(net["http_url"], json={}, timeout=5)
        finally:
            s.close()

    def per_request():
        s = GuardedSession(allow_http=True)
        try:
            return s.get(net["http_url"], timeout=5, proxies={"all": p})
        finally:
            s.close()

    def trust_env_turned_back_on():
        s = GuardedSession(allow_http=True)
        s.trust_env = True
        try:
            return s.post(net["http_url"], json={}, timeout=5)
        finally:
            s.close()

    def adapter_on_a_plain_session():
        s = requests.Session()
        s.trust_env = False
        s.mount("http://", PinnedIPAdapter("front.example", _PUBLIC_IP, tls=False))
        try:
            return s.get(net["http_url"], timeout=5, proxies={"http": p})
        finally:
            s.close()

    return {
        "guarded_post http": lambda: guarded_post(
            net["http_url"], allow_http=True, json={}, timeout=5, proxies={"http": p}
        ),
        "guarded_post https key on an http url": lambda: guarded_post(
            net["http_url"], allow_http=True, json={}, timeout=5, proxies={"https": p}
        ),
        "guarded_post scheme and host key": lambda: guarded_post(
            net["http_url"],
            allow_http=True,
            json={},
            timeout=5,
            proxies={"http://front.example": p},
        ),
        "Session.proxies": on_session,
        "per request on a session": per_request,
        "trust_env turned back on": trust_env_turned_back_on,
        "PinnedIPAdapter on a plain session": adapter_on_a_plain_session,
    }


@pytest.mark.parametrize(
    "how",
    [
        "guarded_post http",
        "guarded_post https key on an http url",
        "guarded_post scheme and host key",
        "Session.proxies",
        "per request on a session",
        "trust_env turned back on",
        "PinnedIPAdapter on a plain session",
    ],
)
def test_a_proxy_is_refused_before_anything_is_dialled(net, monkeypatch, how):
    """Measured before the fix: each of these reached the proxy, and the
    request line carried the hostname for the proxy to resolve."""
    monkeypatch.setenv("HTTP_PROXY", net["proxy_url"])  # used only by trust_env turned back on
    with pytest.raises(SSRFError, match="allow_proxy=True") as caught:
        _explicit_proxy_calls(net)[how]()
    assert net["proxy_url"] not in str(caught.value)  # a proxy URL may carry a password
    assert net["dialled"] == [] and net["proxy"] == [] and net["origin"] == []


@pytest.mark.parametrize(
    "proxies", [{}, {"http": None}, {"http": ""}, {"no_proxy": "front.example"}], ids=repr
)
def test_a_mapping_that_routes_nowhere_is_not_refused(net, proxies):
    """CONTROL against over-refusal: an empty mapping, a scheme mapped to no
    proxy and a bare no_proxy entry route nothing, so they dial directly."""
    r = guarded_post(net["http_url"], allow_http=True, json={}, timeout=5, proxies=dict(proxies))
    assert r.status_code == 200
    assert net["dialled"] == [_PUBLIC_IP] and net["proxy"] == []


# ================================================================ allow_proxy


def test_allow_proxy_routes_plain_http_through_the_named_proxy(net):
    """With allow_proxy the proxy decides: the request line carries the
    hostname and the reply comes from what the PROXY resolved. This is the
    documented cost of the opt-in, not a guarantee of the guard."""
    p = net["proxy_url"]
    r = guarded_post(
        net["http_url"], allow_http=True, allow_proxy=True, json={}, timeout=5, proxies={"http": p}
    )
    assert r.json() == {"from": "internal"}
    assert net["proxy"] == [{"method": "POST", "target": net["http_url"]}]
    assert net["dialled"] == ["127.0.0.1"] and _proxy_dials(net) == 1
    # The address is still vetted first: a forbidden URL is refused before any proxy.
    with pytest.raises(SSRFError):
        guarded_post(
            "http://169.254.169.254/x",
            allow_http=True,
            allow_proxy=True,
            json={},
            timeout=5,
            proxies={"http": p},
        )
    assert len(net["proxy"]) == 1
    # The same on a session, and on an adapter given allow_proxy directly.
    session = GuardedSession(allow_http=True, allow_proxy=True)
    session.proxies = {"http": p}
    try:
        assert session.get(net["http_url"], timeout=5).json() == {"from": "internal"}
    finally:
        session.close()
    plain = requests.Session()
    plain.trust_env = False
    plain.mount(
        "http://", PinnedIPAdapter("front.example", _PUBLIC_IP, tls=False, allow_proxy=True)
    )
    try:
        assert plain.get(net["http_url"], timeout=5, proxies={"http": p}).json() == {
            "from": "internal"
        }
    finally:
        plain.close()
    assert len(net["proxy"]) == 3


def test_allow_proxy_tunnels_https_to_the_vetted_ip_and_verifies_the_hostname(net, tmp_path):
    """Measured before the fix: the CONNECT went to the vetted IP but TLS was
    verified against the IP, so no real certificate could pass."""
    net["add_tls"](tmp_path)
    r = guarded_post(
        net["https_url"],
        allow_proxy=True,
        json={},
        timeout=5,
        verify=net["ca"],
        proxies={"https": net["proxy_url"]},
    )
    assert r.json() == {"from": "tls"}
    assert net["proxy"] == [{"method": "CONNECT", "target": f"{_PUBLIC_IP}:{net['tls_port']}"}]
    assert net["tls_origin"][0]["host"] == f"front.example:{net['tls_port']}"
    # Verification is real through the tunnel too: without the CA it fails.
    with pytest.raises(requests.exceptions.SSLError):
        guarded_post(
            net["https_url"],
            allow_proxy=True,
            json={},
            timeout=5,
            proxies={"https": net["proxy_url"]},
        )


# ================================================================ healthy control


def test_with_no_proxy_anywhere_the_vetted_ip_is_dialled(net, tmp_path):
    r = guarded_post(net["http_url"], allow_http=True, json={"a": 1}, timeout=5)
    assert r.status_code == 200 and r.json()["predictions"] == [0.25]
    assert net["dialled"] == [_PUBLIC_IP]
    session = GuardedSession(allow_http=True)
    try:
        assert session.trust_env is False
        assert session.get(net["http_url"], timeout=5).status_code == 200
    finally:
        session.close()
    net["add_tls"](tmp_path)
    assert guarded_post(net["https_url"], json={}, timeout=5, verify=net["ca"]).json() == {
        "from": "tls"
    }
    assert net["dialled"] == [_PUBLIC_IP] * 3 and net["proxy"] == []


# ================================================================ callers


def _call_api_proxy(url):
    from vfairness.llm.api_proxy import LLMApiProxy

    LLMApiProxy(url, max_retries=0)._post({"messages": []})


def _call_validity_judge(url):
    from vfairness.validity.judge import LlmGroundednessJudge

    LlmGroundednessJudge(url, "m")._complete("system", "user")


def _call_scorer(url):
    from vfairness.llm.scorers import LLMJudgeScorer

    LLMJudgeScorer(url, auth_token="sk-test")._call_judge("some text")


def _call_sidecar(url):
    from vfairness.xai.sidecar_cli import _endpoint_callable

    _endpoint_callable({"endpoint_url": url}, ["f"])(np.array([[1.0]]))


@pytest.mark.parametrize(
    "call",
    [_call_api_proxy, _call_validity_judge, _call_scorer, _call_sidecar],
    ids=["api_proxy", "validity_judge", "llm_scorer", "xai_sidecar"],
)
def test_every_caller_dials_the_vetted_ip_with_a_proxy_in_the_environment(net, monkeypatch, call):
    """The four credential-bearing callers build their own GuardedSession or
    call guarded_post; none may route through the environment's proxy."""
    monkeypatch.setenv("HTTP_PROXY", net["proxy_url"])
    monkeypatch.setenv("ALL_PROXY", net["proxy_url"])
    try:
        call(net["http_url"])
    except Exception:  # noqa: BLE001 - the reply's shape is not under test, the dial is
        pass
    assert net["proxy"] == [] and net["internal"] == []
    assert net["origin"], "the caller never reached the vetted origin"
    assert set(net["dialled"]) == {_PUBLIC_IP}
