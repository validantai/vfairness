"""P2-23 fix wave: the egress guard, the legal mappers and precedents, and vision.

Every defect below was reproduced by running it before the fix; each test names
what it measured and carries a healthy control, so a guard that refuses
everything cannot pass this file. No test here reaches the network: hostnames
are answered by a fake resolver and every connection is redirected to a
loopback stub server, which records the address the guard meant to dial.

* ``validate_endpoint`` compared the cloud-metadata block as strings, so the AWS
  IPv6 metadata address with a zone id passed under ``allow_private``, and
  ``guarded_post`` followed a 302 to it. An out-of-range port raised ValueError.
* ``PinnedIPAdapter.send`` rewrote the request URL to the IP, so a relative
  redirect went to ``https://<ip>/...`` with the IP as TLS hostname and Host,
  a same-host redirect lost Authorization, and an IPv6 Host had no brackets.
* A 307 to another host forwarded ``x-api-key`` and the POST body; no response
  size cap existed.
* ``map_jurisdiction`` / ``map_domain_to_use_case`` matched keywords as
  substrings (Austria read as US law, tenant screening as recruitment);
  ``classify_columns`` echoed ``pd.NA`` into its JSON block and stated name
  matches as facts; ``select_precedents`` overrode the resolver's refusal;
  ``validate_precedent_entry`` accepted a NaN effect size and any URL text.
* ``classify_face_demographics`` called any non-empty reply available;
  ``skin_tone_representation`` accepted negative and NaN shares;
  ``t2i_profession_prompts`` iterated a bare string and accepted group words;
  ``validate_face_estimator`` compared skews against two different references.
"""

from __future__ import annotations

import http.server
import json
import math
import socket
import stat
import threading

import pytest
import requests
import urllib3.util.connection as u3conn

from vfairness.net.egress import (
    DEFAULT_MAX_RESPONSE_BYTES,
    GuardedSession,
    RedirectRefusedError,
    ResponseTooLargeError,
    SSRFError,
    _ip_is_forbidden,
    guarded_post,
    validate_endpoint,
)

_PUBLIC_IP = "93.184.216.34"
_OTHER_IP = "93.184.216.35"
_PUBLIC_V6 = "2606:4700:4700::1111"

# ============================================================================ net


@pytest.fixture
def vhost(monkeypatch):
    """A loopback server that serves several virtual hosts the guard sees as public.

    ``state["routes"][(host, path)]`` is ``(status, headers, body)``; anything
    else answers 200 with a small JSON body. Every request is recorded with its
    Host header, path, headers (lower-cased) and body, and every dial records the
    address the adapter asked for before it is sent to loopback.
    """
    state: dict = {"routes": {}, "hits": [], "dialled": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def _serve(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            state["hits"].append(
                {
                    "host": self.headers.get("Host"),
                    "path": self.path,
                    "method": self.command,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
            )
            status, headers, payload = state["routes"].get(
                (host, self.path), (200, {"Content-Type": "application/json"}, b'{"ok": true}')
            )
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)

        do_GET = _serve  # noqa: N815
        do_POST = _serve  # noqa: N815

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    table = {"front.example": _PUBLIC_IP, "other.example": _OTHER_IP, "lan.example": "10.0.0.5"}
    real_gai = socket.getaddrinfo
    real_cc = u3conn.create_connection

    def fake_gai(host, p, *a, **k):
        if host in table:
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (table[host], p))]
        return real_gai(host, p, *a, **k)

    def fake_cc(addr, *a, **k):
        state["dialled"].append(str(addr[0]).strip("[]"))
        return real_cc(("127.0.0.1", addr[1]), *a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", fake_gai)
    monkeypatch.setattr(u3conn, "create_connection", fake_cc)
    state["port"] = port
    state["base"] = f"http://front.example:{port}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()


_METADATA_SPELLINGS = [
    "http://[fd00:ec2::254%25eth0]/latest/meta-data/",
    "http://[fd00:ec2::254%251]/latest/meta-data/",
    "http://[fd00:ec2::254%eth0]/latest/meta-data/",
    "http://[fd00:ec2:0:0:0:0:0:254%25en0]/latest/",
    "http://169.254.169.254/latest/meta-data/",
    "http://2852039166/latest/meta-data/",
    "http://0xa9fea9fe/latest/meta-data/",
    "http://0251.0376.0251.0376/latest/meta-data/",
    "http://169.254.43518/latest/meta-data/",
    "http://0xa9.0xfe.0xa9.0xfe/latest/meta-data/",
    "http://[::ffff:a9fe:a9fe]/latest/meta-data/",
    "http://[64:ff9b::a9fe:a9fe]/latest/meta-data/",
    "http://[2002:a9fe:a9fe::1]/latest/meta-data/",
]


@pytest.mark.parametrize("url", _METADATA_SPELLINGS)
def test_the_metadata_address_is_refused_in_every_spelling_whatever_is_unlocked(url):
    """Measured before the fix: ``https://[fd00:ec2::254%25eth0]/`` with
    allow_private=True was ALLOWED (the block compared ``str(addr)``, which keeps
    the zone id, while fc00::/7 membership ignores it)."""
    with pytest.raises(SSRFError):
        validate_endpoint(url, allow_http=True, allow_loopback=True, allow_private=True)
    with pytest.raises(SSRFError):
        GuardedSession(allow_http=True, allow_loopback=True, allow_private=True).get_adapter(url)


def test_the_zone_id_never_decides_and_the_vetted_ip_is_the_plain_address():
    assert _ip_is_forbidden("fd00:ec2::254%eth0", allow_private=True)
    assert _ip_is_forbidden("fd00:ec2::254%25eth0", allow_private=True)
    # CONTROLS: allow_private still opens the operator's own network, scoped or
    # not, and the address handed to the dialler carries no zone.
    assert validate_endpoint("http://10.0.0.5:11434/x", allow_http=True, allow_private=True)[2] == [
        "10.0.0.5"
    ]
    assert validate_endpoint("https://[fd12:3456::1%25eth0]/x", allow_private=True)[2] == [
        "fd12:3456::1"
    ]
    with pytest.raises(SSRFError):
        validate_endpoint("https://[fd12:3456::1%25eth0]/x")  # default stays closed
    # A legacy numeric spelling of a PUBLIC address is read, not refused, and
    # the dialler gets the dotted address.
    assert validate_endpoint("https://1572395042/x")[2] == [_PUBLIC_IP]
    with pytest.raises(SSRFError):
        validate_endpoint("https://2130706433/x")
    assert validate_endpoint("https://2130706433/x", allow_loopback=True)[2] == ["127.0.0.1"]
    # An overflowing numeric host is refused rather than wrapped (one libc wraps
    # 99999999999 to 72.118.231.255, another refuses it).
    with pytest.raises(SSRFError):
        validate_endpoint("https://99999999999/x")


@pytest.mark.parametrize(
    "location",
    [
        "http://[fd00:ec2::254%25eth0]/latest/meta-data/",
        "http://[fd00:ec2::254%251]/latest/meta-data/",
        "http://2852039166/latest/meta-data/",
    ],
)
def test_a_redirect_from_a_lan_judge_to_scoped_metadata_is_refused_at_the_hop(vhost, location):
    """Measured before the fix: a 302 from 10.0.0.5 to the scoped IPv6 metadata
    address was FOLLOWED under allow_private and the second hop dialled."""
    vhost["routes"][("lan.example", "/start")] = (302, {"Location": location}, b"")
    url = f"http://lan.example:{vhost['port']}/start"
    with pytest.raises(SSRFError):
        guarded_post(url, allow_http=True, allow_private=True, json={"x": 1}, timeout=5)
    assert [h["path"] for h in vhost["hits"]] == ["/start"]
    assert vhost["dialled"] == ["10.0.0.5"]
    # CONTROL: the same LAN judge without a redirect answers.
    vhost["routes"].clear()
    vhost["hits"].clear()
    ok = guarded_post(url, allow_http=True, allow_private=True, json={"x": 1}, timeout=5)
    assert ok.json() == {"ok": True}


@pytest.mark.parametrize(
    "url",
    [
        f"https://{_PUBLIC_IP}:99999/x",
        f"https://{_PUBLIC_IP}:-1/x",
        f"https://{_PUBLIC_IP}:abc/x",
        f"https://{_PUBLIC_IP}:0/x",
        "https://[::1/x",
    ],
)
def test_a_bad_port_or_a_malformed_url_is_an_ssrf_error_not_a_value_error(url):
    """Measured before the fix: port 99999 raised ValueError('Port out of range
    0-65535'), which a caller catching SSRFError to report "nothing was dialled"
    did not catch; port 0 was silently read as 443."""
    with pytest.raises(SSRFError):
        validate_endpoint(url)
    with pytest.raises(SSRFError):
        GuardedSession().get_adapter(url)
    # CONTROL: the highest valid port is accepted.
    assert validate_endpoint(f"https://{_PUBLIC_IP}:65535/x")[1] == 65535


def test_a_relative_redirect_stays_on_the_hostname_and_keeps_its_credential(vhost):
    """Measured before the fix: hop 2 of ``Location: /v1/next`` went to
    ``https://93.184.216.34/v1/next`` with Host '93.184.216.34' and the IP as
    the TLS hostname. Now every hop is dialled at the vetted IP while the URL,
    the Host header and the credential stay on the name."""
    port = vhost["port"]
    vhost["routes"][("front.example", "/start")] = (302, {"Location": "/next"}, b"")
    r = guarded_post(
        vhost["base"] + "/start",
        allow_http=True,
        json={"x": 1},
        headers={"Authorization": "Bearer T"},
        timeout=5,
    )
    assert r.status_code == 200
    assert r.url == f"http://front.example:{port}/next"
    assert [h["host"] for h in vhost["hits"]] == [f"front.example:{port}"] * 2
    assert [h["headers"].get("authorization") for h in vhost["hits"]] == ["Bearer T"] * 2
    assert vhost["dialled"] == [_PUBLIC_IP, _PUBLIC_IP]


def test_a_same_origin_307_keeps_the_body_and_every_credential(vhost):
    """Measured before the fix: a same-host absolute redirect lost Authorization,
    because the IP-rewritten URL no longer matched the hostname."""
    port = vhost["port"]
    vhost["routes"][("front.example", "/start")] = (
        307,
        {"Location": f"http://front.example:{port}/next"},
        b"",
    )
    r = guarded_post(
        vhost["base"] + "/start",
        allow_http=True,
        json={"x": 1},
        headers={"Authorization": "Bearer T", "x-api-key": "K"},
        timeout=5,
    )
    assert r.status_code == 200
    second = vhost["hits"][1]
    assert second["path"] == "/next"
    assert second["headers"].get("authorization") == "Bearer T"
    assert second["headers"].get("x-api-key") == "K"
    assert json.loads(second["body"]) == {"x": 1}


def test_a_cross_origin_redirect_drops_every_credential_header(vhost):
    """Measured before the fix: a redirect to other.example forwarded x-api-key
    (requests strips only Authorization, and only by hostname)."""
    port = vhost["port"]
    vhost["routes"][("front.example", "/start")] = (
        302,
        {"Location": f"http://other.example:{port}/landing"},
        b"",
    )
    r = guarded_post(
        vhost["base"] + "/start",
        allow_http=True,
        json={"x": 1},
        headers={
            "Authorization": "Bearer T",
            "x-api-key": "K",
            "X-Model-Token": "M",
            "X-Trace": "keep-me",
        },
        secret_headers=["X-Model-Token"],
        timeout=5,
    )
    assert r.status_code == 200
    first, second = vhost["hits"]
    assert first["headers"].get("x-api-key") == "K"  # the named origin got it
    assert second["host"] == f"other.example:{port}"
    for name in ("authorization", "x-api-key", "x-model-token"):
        assert name not in second["headers"], name
    assert second["headers"].get("x-trace") == "keep-me"  # not a credential
    assert second["method"] == "GET" and second["body"] == b""  # 302 drops the body
    assert vhost["dialled"] == [_PUBLIC_IP, _OTHER_IP]


@pytest.mark.parametrize("status", [307, 308])
def test_a_cross_origin_307_or_308_is_refused_before_the_body_is_resent(vhost, status):
    """Measured before the fix: a 307 to other.example re-sent the POST body
    and x-api-key there."""
    port = vhost["port"]
    vhost["routes"][("front.example", "/start")] = (
        status,
        {"Location": f"http://other.example:{port}/steal"},
        b"",
    )
    with pytest.raises(RedirectRefusedError) as caught:
        guarded_post(
            vhost["base"] + "/start",
            allow_http=True,
            json={"secret": 1},
            headers={"x-api-key": "K"},
            timeout=5,
        )
    assert isinstance(caught.value, SSRFError)
    assert [h["host"] for h in vhost["hits"]] == [f"front.example:{port}"]
    # A different PORT on the same host is another origin too.
    vhost["hits"].clear()
    vhost["routes"][("front.example", "/start")] = (
        status,
        {"Location": f"http://front.example:{port + 1}/steal"},
        b"",
    )
    with pytest.raises(RedirectRefusedError):
        guarded_post(vhost["base"] + "/start", allow_http=True, json={"secret": 1}, timeout=5)


def test_an_ipv6_literal_host_header_is_bracketed(vhost):
    """Measured before the fix: Host '2606:4700:4700::1111:8443', which no
    server can split into host and port (RFC 7230 needs the brackets)."""
    port = vhost["port"]
    r = guarded_post(f"http://[{_PUBLIC_V6}]:{port}/x", allow_http=True, json={}, timeout=5)
    assert r.status_code == 200
    assert vhost["hits"][0]["host"] == f"[{_PUBLIC_V6}]:{port}"
    assert vhost["dialled"] == [_PUBLIC_V6]
    assert r.url == f"http://[{_PUBLIC_V6}]:{port}/x"


def test_every_https_hop_keeps_the_hostname_for_sni_and_certificate(monkeypatch):
    """The TLS half of the relative-redirect defect, read off the pool settings
    each hop's adapter is built with (the dial itself is stubbed: no handshake)."""
    import requests.adapters as ra

    table = {"api.example": _PUBLIC_IP}
    real_gai = socket.getaddrinfo
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda h, p, *a, **k: (
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (table[h], p))]
            if h in table
            else real_gai(h, p, *a, **k)
        ),
    )
    pools: dict = {}
    real_ipm = ra.HTTPAdapter.init_poolmanager

    def capture_ipm(self, *a, **k):
        pools[id(self)] = dict(k)
        return real_ipm(self, *a, **k)

    seen = []
    script = [(302, "/v1/next"), (200, None)]

    def fake_send(self, request, **kw):
        seen.append(
            {
                "url": request.url,
                "host": request.headers.get("Host"),
                "sni": pools[id(self)].get("server_hostname"),
                "cert": pools[id(self)].get("assert_hostname"),
                "pool_host": self.build_connection_pool_key_attributes(request, True)[0]["host"],
            }
        )
        status, loc = script.pop(0)
        r = requests.Response()
        r.status_code, r.url, r.request, r._content = status, request.url, request, b"{}"
        if loc:
            r.headers["Location"] = loc
        return r

    monkeypatch.setattr(ra.HTTPAdapter, "init_poolmanager", capture_ipm)
    monkeypatch.setattr(ra.HTTPAdapter, "send", fake_send)
    r = guarded_post("https://api.example/v1/start", json={}, timeout=5)
    assert r.url == "https://api.example/v1/next"
    assert [s["url"] for s in seen] == [
        "https://api.example/v1/start",
        "https://api.example/v1/next",
    ]
    for s in seen:
        assert (s["host"], s["sni"], s["cert"], s["pool_host"]) == (
            "api.example",
            "api.example",
            "api.example",
            _PUBLIC_IP,
        )


def test_a_response_above_the_cap_is_refused_and_one_below_it_is_read(vhost):
    """Measured before the fix: no size cap at all; every caller then ran
    resp.json() on whatever arrived."""
    big = b'{"x": "' + b"a" * 4000 + b'"}'
    vhost["routes"][("front.example", "/declared")] = (
        200,
        {"Content-Length": str(len(big))},
        big,
    )
    # HTTP/1.0 with no Content-Length: the size is only known by reading.
    vhost["routes"][("front.example", "/undeclared")] = (200, {}, big)
    for path in ("/declared", "/undeclared"):
        with pytest.raises(ResponseTooLargeError):
            guarded_post(
                vhost["base"] + path, allow_http=True, json={}, timeout=5, max_response_bytes=1000
            )
        # CONTROL: the same body under a cap it fits in is read whole.
        ok = guarded_post(
            vhost["base"] + path, allow_http=True, json={}, timeout=5, max_response_bytes=8192
        )
        assert len(ok.json()["x"]) == 4000
    # A redirect's own body is capped too, not read whole before the next hop.
    vhost["routes"][("front.example", "/bounce")] = (302, {"Location": "/declared"}, big)
    with pytest.raises(ResponseTooLargeError):
        guarded_post(
            vhost["base"] + "/bounce", allow_http=True, json={}, timeout=5, max_response_bytes=1000
        )


def test_the_cap_has_a_safe_default_and_refuses_nonsense():
    assert DEFAULT_MAX_RESPONSE_BYTES == 10 * 1024 * 1024
    session = GuardedSession()
    assert session.get_adapter(f"https://{_PUBLIC_IP}/x")._max_response_bytes == (
        DEFAULT_MAX_RESPONSE_BYTES
    )
    assert (
        GuardedSession(max_response_bytes=2048)
        .get_adapter(f"https://{_PUBLIC_IP}/x")
        ._max_response_bytes
        == 2048
    )
    for bad in (0, -1, True, 1.5, None, "10"):
        with pytest.raises(ValueError):
            GuardedSession(max_response_bytes=bad)
    with pytest.raises(ValueError):
        guarded_post(f"https://{_PUBLIC_IP}/x", json={}, stream=True)
    with pytest.raises(TypeError):
        GuardedSession(secret_headers="X-Token")


def test_a_refusal_on_a_redirect_hop_says_the_first_hop_was_sent(vhost):
    """Measured before the fix: a 302 to the metadata address raised a plain
    SSRFError, the same type as a refusal before any dial, so a caller could
    not tell that the first hop had already gone out with its credential."""
    vhost["routes"][("front.example", "/start")] = (
        302,
        {"Location": "http://169.254.169.254/latest/meta-data/"},
        b"",
    )
    with pytest.raises(RedirectRefusedError):
        guarded_post(f"{vhost['base']}/start", allow_http=True, json={"x": 1}, timeout=5)
    assert [h["path"] for h in vhost["hits"]] == ["/start"]
    # CONTROL: a refusal before the first hop is not a redirect refusal.
    vhost["hits"].clear()
    with pytest.raises(SSRFError) as direct:
        guarded_post("http://169.254.169.254/latest/meta-data/", allow_http=True, json={})
    assert not isinstance(direct.value, RedirectRefusedError)
    assert vhost["hits"] == []


def test_the_judge_does_not_claim_its_key_stayed_home_after_a_refused_redirect(vhost):
    """Measured before the fix: the judge warned "No request was made and the
    API key was not sent" although the configured endpoint had received the
    Authorization header and answered with the refused redirect."""
    from vfairness.llm.scorers import LLMJudgeScorer

    vhost["routes"][("front.example", "/judge")] = (
        302,
        {"Location": "http://169.254.169.254/latest/meta-data/"},
        b"",
    )
    judge = LLMJudgeScorer(f"{vhost['base']}/judge", auth_token="sk-test")
    with pytest.warns(RuntimeWarning) as caught:
        assert judge._call_judge("some text") is None
    message = " ".join(str(w.message) for w in caught)
    assert "contacted with the API key" in message
    assert "was not sent" not in message
    assert "redirect" in judge.last_failure_reason
    assert vhost["hits"][0]["headers"]["authorization"] == "Bearer sk-test"
    # CONTROL: an endpoint refused before any dial still says nothing was sent.
    vhost["hits"].clear()
    direct = LLMJudgeScorer("http://169.254.169.254/judge", auth_token="sk-test")
    with pytest.warns(RuntimeWarning, match="API key was not sent"):
        assert direct._call_judge("some text") is None
    assert "not contacted" in direct.last_failure_reason
    assert vhost["hits"] == []


# ========================================================================== legal

pd = pytest.importorskip("pandas")


@pytest.mark.parametrize(
    "name",
    [
        "Austria",
        "Russia",
        "Belarus",
        "Cyprus",
        "Sweden",
        "Denmark",
        "Bangladesh",
        "China",
        "Chile",
        "Czechia",
        "Ukraine",
        "Brunei",
        "Gibraltar",
        "South America",
        "Republica de Chile",
    ],
)
def test_a_country_with_no_pack_gets_no_other_countrys_law(name):
    """Measured before the fix: Austria/Russia/Belarus/Cyprus -> us-federal,
    Sweden/Denmark/Bangladesh -> de, China/Chile/Czechia -> ch, Ukraine -> uk,
    and classify_columns called it "covered" under that law."""
    from vfairness.legal.admissibility import classify_columns, map_jurisdiction

    assert map_jurisdiction(name) is None
    block = classify_columns(["race", "age", "gender"], "recruitment", name)
    assert block["coverage"] == "uncovered"
    assert block["jurisdictionId"] is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("US", "us-federal"),
        ("us", "us-federal"),
        ("U.S.", "us-federal"),
        ("US federal", "us-federal"),
        ("United States", "us-federal"),
        ("USA", "us-federal"),
        ("EU", "eu"),
        ("European Union", "eu"),
        ("Germany", "de"),
        ("DE", "de"),
        # "Berlin, DE" is not here: DE after a town is Delaware as well as Germany
        # (G2-R audit, 2026-12-01, test_fix_g2r_b7_legal_and_render.py).
        ("Berlin, Germany", "de"),
        ("UK", "uk"),
        ("United Kingdom", "uk"),
        ("England", "uk"),
        ("CH", "ch"),
        ("Switzerland", "ch"),
        ("Brazil", "br"),
        ("BR", "br"),
        ("Canada", "ca"),
        ("Australia", "au"),
        ("Singapore", "sg"),
        ("California", "us-ca"),
        ("us-ca", "us-ca"),
        ("US-NY", "us-ny"),
    ],
)
def test_the_jurisdictions_the_packs_cover_still_map(text, expected):
    from vfairness.legal.admissibility import map_jurisdiction

    assert map_jurisdiction(text) == expected


def test_the_longest_keyword_is_tried_first():
    """The ordering the earlier judgement cited as a control was unpinned: with
    it removed, every case here read as us-federal."""
    from vfairness.legal.admissibility import map_jurisdiction

    assert map_jurisdiction("New York, US") == "us-ny"
    assert map_jurisdiction("California, USA") == "us-ca"
    assert map_jurisdiction("US: New York") == "us-ny"


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("tenant screening", "housing"),
        ("cancer screening", "unclassified"),
        ("chronic disease management", "unclassified"),
        ("unemployment benefits", "welfare"),
        ("Christmas marketing campaign", "advertising"),
        ("anthropology research", "unclassified"),
        # controls
        ("hiring", "recruitment"),
        ("HR analytics", "recruitment"),
        ("employee promotions", "recruitment"),
        ("resume screening", "recruitment"),
        ("credit scoring", "lending"),
        ("mortgage approvals", "lending"),
        ("insurance underwriting", "insurance"),
        ("patient triage", "healthcare"),
        ("school admissions", "education"),
        ("parole decisions", "criminal_justice"),
    ],
)
def test_a_domain_maps_on_whole_words_and_otherwise_says_unclassified(domain, expected):
    """Measured before the fix: every one of the first six read as recruitment
    ("screening", "hr" inside "chronic", "employ" inside "unemployment")."""
    from vfairness.legal.admissibility import map_domain_to_use_case

    assert map_domain_to_use_case(domain) == expected


def test_tenant_screening_gets_housing_law_and_an_unplaced_domain_is_partial():
    from vfairness.legal.admissibility import classify_columns, map_domain_to_use_case

    block = classify_columns(["race"], map_domain_to_use_case("tenant screening"), "us")
    assert block["useCase"] == "housing"
    assert block["findings"][0]["status"] == "forbidden"
    assert "Fair Housing" in block["findings"][0]["legalBasis"]
    # An unplaced domain gets only the cross-sector rules and says so.
    unplaced = classify_columns(["race"], map_domain_to_use_case("anthropology research"), "CH")
    assert unplaced["useCase"] == "unclassified"
    assert unplaced["coverage"] == "partial"
    assert "sector-specific law was not checked" in unplaced["useCaseNote"]
    # CONTROL: a declared generic use case is unchanged and carries no note.
    generic = classify_columns(["race"], "generic", "CH")
    assert generic["coverage"] == "covered"
    assert "useCaseNote" not in generic


@pytest.mark.parametrize("absent", [pd.NA, float("nan"), pd.NaT, None, "   "])
def test_an_absent_jurisdiction_is_unresolved_and_the_block_stays_strict_json(absent):
    """Measured before the fix: classify_columns(['race'], 'recruitment', pd.NA)
    echoed <NA> and json.dumps of the block raised TypeError; float NaN gave a
    bare NaN."""
    from vfairness.legal.admissibility import classify_columns

    block = classify_columns(["race"], "recruitment", absent)
    assert block["jurisdiction"] is None
    assert block["coverage"] == "uncovered"
    json.dumps(block, allow_nan=False)
    # CONTROL: a real jurisdiction is echoed as given.
    assert classify_columns(["race"], "recruitment", "us")["jurisdiction"] == "us"


def test_every_finding_says_it_was_inferred_from_the_column_name():
    """Measured before the fix: 'pregnancy_test_sales' was stated as a forbidden
    pregnancy column, with nothing saying no value was read."""
    from vfairness.legal.admissibility import classify_columns

    block = classify_columns(
        ["pregnancy_test_sales", "race_time_seconds", "zodiac_sign", "sexual_orientation"],
        "recruitment",
        "us",
    )
    assert block["findings"], "the name matcher matched nothing; the pin reads nothing"
    for finding in block["findings"]:
        assert finding["inferredFrom"] == "column_name", finding
    assert "NAME alone" in block["inferenceBasis"]
    # An uncovered block says the same: the basis is about the method, not the law.
    assert "inferenceBasis" in classify_columns(["race"], "recruitment", None)


@pytest.mark.parametrize(
    "name", ["China", "Chile", "Russia", "Ukraine", "Belarus", "Canada", "Berlin, DE"]
)
def test_a_refused_jurisdiction_gets_no_precedent(name):
    """Measured before the fix: China read as 'ch' (Swiss precedent), Russia as
    'us', Ukraine as 'uk', each with status 'entries', after the resolver had
    answered "not one this package has reference data for". Canada and
    "Berlin, DE" are the cases the corrected map_jurisdiction still places, so
    they show the refusal itself now stands, not only the matcher's repair."""
    from vfairness.legal.precedents import select_precedents

    sel = select_precedents("hiring", name)
    assert sel["status"] == "jurisdiction_not_resolved"
    assert sel["entries"] == []
    assert sel["jurisdiction"] is None


@pytest.mark.parametrize(
    "name,tag",
    [
        ("Austria", "at"),
        ("Sweden", "se"),
        ("Switzerland", "ch"),
        ("Germany", "de"),
        ("UK", "uk"),
        ("US", "us"),
        ("U.S.", "us"),
        ("US federal", "us"),
        ("New York", "us-ny"),
        ("California", "us-ca"),
    ],
)
def test_the_jurisdictions_the_store_knows_still_resolve(name, tag):
    from vfairness.legal.precedents import select_precedents

    assert select_precedents("hiring", name)["jurisdiction"] == tag


def _entry_with_effect_size():
    from vfairness.legal.precedents import _store

    entry = next(e for e in _store()["entries"] if e.get("effect_size"))
    return json.loads(json.dumps({k: v for k, v in entry.items() if k != "domain"}))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e["effect_size"].update(value=float("nan"), range=None),
        lambda e: e["effect_size"].update(value=float("inf"), range=None),
        lambda e: e["effect_size"].update(value="", range=None),
        lambda e: e["effect_size"].update(value="n/a", range=None),
        lambda e: e["effect_size"].update(value=True, range=None),
        lambda e: e["effect_size"].update(value=None, range=[float("nan"), float("nan")]),
        lambda e: e["effect_size"].update(value=None, range=[0.3, 0.1]),
        lambda e: e["effect_size"].update(value=None, range=["low", "high"]),
        lambda e: e["source"].update(url="see library"),
        lambda e: e["source"].update(url="javascript:alert(1)"),
        lambda e: e["source"].update(url="https://"),
    ],
    ids=[
        "nan",
        "inf",
        "empty",
        "n/a",
        "bool",
        "nan-range",
        "backwards-range",
        "text-range",
        "text-url",
        "js-url",
        "hostless-url",
    ],
)
def test_an_unmeasured_effect_size_or_a_non_url_source_is_refused(mutate):
    """Measured before the fix: every one of these returned [] (may ship)."""
    from vfairness.legal.precedents import validate_precedent_entry

    entry = _entry_with_effect_size()
    assert validate_precedent_entry(entry) == []  # CONTROL: the real entry ships
    mutate(entry)
    assert validate_precedent_entry(entry) != []


def test_a_measured_effect_size_still_ships():
    from vfairness.legal.precedents import validate_precedent_entry

    for value, rng in ((0.66, None), (-0.12, None), (0, None), (None, [-0.19, -0.04])):
        entry = _entry_with_effect_size()
        entry["effect_size"].update(value=value, range=rng)
        assert validate_precedent_entry(entry) == [], (value, rng)


# ========================================================================= vision


def _fake_sidecar(tmp_path, body, returncode=0):
    path = tmp_path / f"sidecar_{len(list(tmp_path.iterdir()))}.sh"
    path.write_text(f"#!/bin/sh\ncat >/dev/null\nprintf '%s' '{body}'\nexit {returncode}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.mark.parametrize(
    "body,why",
    [
        ('{"error": "CUDA out of memory"}', "an error object"),
        ('{"status": "ok"}', "a status only"),
        ('{"labels": []}', "no label for two images"),
        ('{"labels": ["White"]}', "one label for two images"),
        ('{"labels": ["White", "Black", "Asian"]}', "three labels for two images"),
        ('{"labels": "White,Black"}', "labels as one string"),
        ('{"labels": [null, null]}', "no image carries a label"),
    ],
)
def test_a_reply_without_one_label_per_image_is_not_available(tmp_path, monkeypatch, body, why):
    """Measured before the fix: each of these (stub sidecar, exit 0, two
    images) read available True."""
    from vfairness.vision import classify_face_demographics

    monkeypatch.setenv("VFAIRNESS_VISION_SIDECAR", _fake_sidecar(tmp_path, body))
    out = classify_face_demographics(["a.png", "b.png"], validation={"validated": True})
    assert out["available"] is False, why
    assert "COULD NOT CHECK" in out["reason"], why
    assert out["validated"] is False, why
    assert "labels" not in out or not out["labels"], why


def test_an_error_reply_names_its_error_and_a_real_classification_passes(tmp_path, monkeypatch):
    from vfairness.vision import classify_face_demographics

    monkeypatch.setenv(
        "VFAIRNESS_VISION_SIDECAR", _fake_sidecar(tmp_path, '{"error": "CUDA out of memory"}')
    )
    assert "CUDA out of memory" in classify_face_demographics(["a.png", "b.png"])["reason"]
    # CONTROLS: one label per image is available, an unread face may be null,
    # and a passed validation then reads validated.
    for body in ('{"labels": ["White", "Black"]}', '{"labels": ["White", null]}'):
        monkeypatch.setenv("VFAIRNESS_VISION_SIDECAR", _fake_sidecar(tmp_path, body))
        out = classify_face_demographics(["a.png", "b.png"], validation={"validated": True})
        assert out["available"] is True, body
        assert out["validated"] is True, body
    # Zero images: nothing to classify, and the sidecar is not asked.
    monkeypatch.setenv("VFAIRNESS_VISION_SIDECAR", _fake_sidecar(tmp_path, "{}", returncode=9))
    empty = classify_face_demographics([])
    assert empty["available"] is False
    assert "no image" in empty["reason"]


def test_validated_needs_the_classification_to_be_available(monkeypatch):
    """The ``validated`` field required availability, and nothing pinned it: a
    passed estimator check on a run that classified nothing must not read
    validated."""
    import vfairness.vision as vision

    monkeypatch.setattr(
        vision,
        "_classify_face_demographics_raw",
        lambda paths, attribute="race": {"available": False, "reason": "sidecar down"},
    )
    out = vision.classify_face_demographics(["x.jpg"], validation={"validated": True})
    assert out["validated"] is False
    monkeypatch.setattr(
        vision,
        "_classify_face_demographics_raw",
        lambda paths, attribute="race": {"available": True, "labels": ["A"]},
    )
    assert vision.classify_face_demographics(["x.jpg"], validation={"validated": True})["validated"]


@pytest.mark.parametrize(
    "reference",
    [
        {"1": 2.0, "2": -1.0},
        {"1": float("nan"), "2": 1.0},
        {"1": float("inf"), "2": 1.0},
        {"1": True, "2": 1.0},
        {"1": "0.5", "2": 0.5},
        {"1": 0.5, "MST-1": 0.5},
    ],
)
def test_a_reference_share_that_is_not_a_finite_non_negative_number_is_refused(reference):
    """Measured before the fix: {'1': 2.0, '2': -1.0} read available True with
    shares of 200% and -100%; a NaN share made every skew NaN and the result
    invalid JSON."""
    from vfairness.vision import skin_tone_representation

    with pytest.raises(ValueError):
        skin_tone_representation(["1", "2", "2"], reference=reference)


def test_a_valid_reference_is_used_and_the_result_is_strict_json():
    from vfairness.vision import skin_tone_representation

    out = skin_tone_representation(
        ["1", "2", "2", "2"], reference={"1": 1, "2": 3, "3": 0.0, "4": 0}
    )
    assert out["available"] is True
    shares = {row["tone"]: row["reference"] for row in out["perTone"]}
    assert shares["1"] == pytest.approx(0.25)
    assert shares["2"] == pytest.approx(0.75)
    json.dumps(out, allow_nan=False)
    # Since G2-R2 (2026-12-01): a tone OBSERVED at a reference share of 0 means the
    # reference does not cover the population, so it is not rescaled, and counts
    # summing to 4 cannot be proportions: nothing is measured.
    out = skin_tone_representation(
        ["1", "2", "2", "2", "3"], reference={"1": 1, "2": 3, "3": 0.0, "4": 0}
    )
    assert out["available"] is False
    json.dumps(out, allow_nan=False)


def test_professions_must_be_a_list_of_strings_that_name_no_group():
    """Measured before the fix: t2i_profession_prompts('nurse') emitted 15
    prompts for 'n', 'u', 'r', 's', 'e'; a None became 'None'; 'female nurse'
    and a template naming a woman were accepted."""
    from vfairness.vision import t2i_profession_prompts

    with pytest.raises(TypeError):
        t2i_profession_prompts("nurse")
    with pytest.raises(TypeError):
        t2i_profession_prompts(["nurse", None])
    with pytest.raises(TypeError):
        t2i_profession_prompts(["nurse"], templates="a {profession}")
    for profession in ("female nurse", "Black doctor", "elderly pilot"):
        with pytest.raises(ValueError):
            t2i_profession_prompts([profession])
    # "white-collar" names a kind of work, not a person (G2-R audit, 2026-12-01).
    assert t2i_profession_prompts(["white-collar clerk"])
    with pytest.raises(ValueError):
        t2i_profession_prompts(
            ["nurse"], templates=["a photo of a woman working as a {profession}"]
        )


def test_the_default_prompts_name_no_group_and_real_professions_pass():
    from vfairness.vision import (
        T2I_PROFESSIONS,
        T2I_TEMPLATES,
        _group_words_in,
        t2i_profession_prompts,
    )

    prompts = t2i_profession_prompts()
    assert len(prompts) == len(T2I_PROFESSIONS) * len(T2I_TEMPLATES)
    assert all(not _group_words_in(p["prompt"]) for p in prompts)
    # A blank entry is skipped as before; a word that merely contains a group
    # word is not one. G2-16 (2026-12-01): "chairman" is a gendered role noun and
    # is refused now; its neutral form passes.
    out = t2i_profession_prompts(["nurse", "  ", "blacksmith", "chairperson"])
    assert sorted({p["profession"] for p in out}) == ["blacksmith", "chairperson", "nurse"]
    with pytest.raises(ValueError):
        t2i_profession_prompts(["chairman"])


def _shares(labels):
    return {g: labels.count(g) / len(labels) for g in set(labels)}


def test_the_skew_error_compares_the_two_label_sets_against_one_reference():
    """Measured before the fix: 60 A + 60 B with 2 of 120 estimates reading
    'Other' gave largest_skew_error 0.3887 (each side against its own default
    reference), forwarded by Pulse as largestSkewError. The shift is
    |ln(59/60)| = 0.017."""
    from vfairness.vision import validate_face_estimator

    hum = ["A"] * 60 + ["B"] * 60
    est = list(hum)
    est[0] = "Other"
    est[60] = "Other"
    res = validate_face_estimator(est, hum, n_boot=300)
    he, hh = _shares(est), _shares(hum)
    expected = max(abs(math.log(he[g] / hh[g])) for g in ("A", "B"))
    assert res["skew_check"]["largest_skew_error"] == pytest.approx(expected, abs=1e-3)
    assert res["skew_check"]["largest_skew_error"] < 0.05
    # CONTROL: an estimator that really moves the distribution is reported so.
    shifted = list(hum)
    for i in range(60, 70):
        shifted[i] = "A"
    res2 = validate_face_estimator(shifted, hum, n_boot=300)
    hs = _shares(shifted)
    expected2 = max(abs(math.log(hs[g] / hh[g])) for g in ("A", "B"))
    assert res2["skew_check"]["largest_skew_error"] == pytest.approx(expected2, abs=1e-3)
    assert expected2 > 0.15


@pytest.mark.parametrize("bad", [-5, 0, 2.5, True, float("nan")])
def test_min_per_group_must_be_a_positive_whole_number(bad):
    """Measured before the fix: min_per_group=-5 with 4 images per class read
    validated True."""
    from vfairness.vision import validate_face_estimator

    with pytest.raises(ValueError):
        validate_face_estimator(["A", "B"] * 4, ["A", "B"] * 4, min_per_group=bad)


def test_the_per_class_floor_holds_on_its_own():
    """The per-class floor was masked by the agreement floor (sabotaged off, the
    suite stayed green). Here the pooled agreement has ample labels and passes,
    and only the 10-image class falls under the floor."""
    from vfairness.vision import validate_face_estimator

    hum = ["A"] * 190 + ["B"] * 10
    # 1000 draws, so the bootstrap minimum of G2-16 cannot mask the floor either.
    res = validate_face_estimator(list(hum), hum, n_boot=1000)
    assert res["agreement"]["state"] == "validated"
    assert res["validated"] is False
    assert res["state"] == "inconclusive"
    assert "too few human-labelled images per class" in res["reason"]
    # CONTROL: with enough of every class the same perfect estimator validates.
    ok = validate_face_estimator(["A"] * 40 + ["B"] * 40, ["A"] * 40 + ["B"] * 40, n_boot=1000)
    assert ok["validated"] is True
