"""First examination of ten public units that reached the surface on harden/p2-wave2.

Three helpers of ``vfairness._favourable`` became public when ``vfairness.mcp.tools``
imported them by name, and seven units of ``vfairness.net.egress`` came with the
P2-23 egress fix. Each was run on healthy and degenerate input before it was
graded. Six defects were found and are pinned here, each with a healthy control:

* ``normalise_label`` turned ``True`` into "true", so it never agreed with ``1``
  as its own docstring promised: ``rank_intervals`` read a boolean outcome under
  ``favourable_value=1`` as unfavourable in every row. Integers went through
  float, so 2**53 and 2**53 + 1 compared equal.
* ``favourable_value_for`` read NaN, ``pd.NA`` and ``NaT`` as a declaration, so a
  NaN coded the rows whose text was "nan" as the favourable outcome, and
  ``higher_is_favourable={col: nan}`` declared "higher is favourable".
* ``resolve_favourable_label`` read a ``favourable_values`` that is not a mapping
  as no declaration, so ``favourable_values="denied"`` measured with "approved"
  favourable. Its caller ``statistical._continuous_direction`` took ``bool()`` of
  the declaration, so the text "False" declared higher-is-favourable. And a
  column holding only 1 read "assumed: 1 is favourable", although the rule is
  that 1 means favourable only against 0.
* ``GuardedSession.resolve_redirects`` named the first origin as the one whose
  redirect was refused, also when that origin's redirect had been followed.

The network tests never leave the machine: hostnames are answered by a fake
resolver and every dial is sent to a loopback stub that records the address the
adapter meant to dial, as in tests/test_fix_p2_23_net_legal_vision.py.
"""

from __future__ import annotations

import http.server
import socket
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
import requests
import urllib3.util.connection as u3conn

from vfairness._favourable import (
    code_decision_column,
    favourable_value_for,
    normalise_label,
    resolve_favourable_label,
)
from vfairness.net.egress import (
    PinnedIPAdapter,
    RedirectRefusedError,
    SSRFError,
    guarded_post,
)

_PUBLIC_IP = "93.184.216.34"
_OTHER_IP = "93.184.216.35"
_PUBLIC_V6 = "2606:4700:4700::1111"

# ===================================================================== _favourable


@pytest.mark.parametrize(
    "value",
    [
        1,
        1.0,
        "1",
        " 1 ",
        "01",
        True,
        np.int64(1),
        np.float32(1.0),
        np.bool_(True),
        "true",
        " TRUE ",
    ],
)
def test_every_spelling_of_one_and_true_normalises_alike(value):
    assert normalise_label(value) == "1"


@pytest.mark.parametrize("value", [0, 0.0, -0.0, "0", False, np.bool_(False), "false", "False"])
def test_every_spelling_of_zero_and_false_normalises_alike(value):
    assert normalise_label(value) == "0"


def test_integers_are_read_exactly_and_absence_never_reads_as_a_code():
    big = 2**53
    assert normalise_label(big) != normalise_label(big + 1)
    assert normalise_label(str(big + 1)) == str(big + 1) == normalise_label(big + 1)
    assert normalise_label(np.int64(big + 1)) == str(big + 1)
    # A declaration of a label the column does not hold no longer matches its neighbour.
    assert resolve_favourable_label([big + 1, 0], "y", {"y": big})[0] is None
    assert resolve_favourable_label([big + 1, 0], "y", {"y": big + 1})[:2] == (big + 1, "declared")
    for absent in (float("nan"), np.nan, pd.NA, pd.NaT, None):
        assert normalise_label(absent) not in {"0", "1"}
    # CONTROLS: text and non-integral numbers read as before.
    assert normalise_label("  Approved ") == "approved"
    assert normalise_label(1.5) == normalise_label("1.5") == "1.5"
    assert normalise_label("1e3") == "1000"


def test_true_and_one_are_one_declaration():
    assert resolve_favourable_label([False, True], "y", {"y": 1})[:2] == (True, "declared")
    assert resolve_favourable_label([0, 1], "y", {"y": True})[:2] == (1, "declared")
    assert resolve_favourable_label(["false", "true"], "y", {"y": True})[:2] == ("true", "declared")
    # CONTROLS: the code rule still holds (1 only against 0), and a word is a word.
    assert resolve_favourable_label([True, False], "y")[:2] == (True, "assumed: 1 is favourable")
    assert resolve_favourable_label([1, 2], "y")[0] is None
    assert resolve_favourable_label(["denied", "approved"], "y")[0] == "approved"


@pytest.mark.parametrize("lone", [[1], ["1"], [1.0], [True], ["true"], [np.int64(1)]], ids=repr)
def test_a_code_with_no_opposite_is_not_read_as_favourable(lone):
    """Measured before the fix: [1] alone read "assumed: 1 is favourable" (all()
    over no other label is True), although 1 means favourable only against 0."""
    label, basis, reason = resolve_favourable_label(lone, "y")
    assert (label, basis) == (None, None)
    assert "1 means favourable only against 0" in reason
    # CONTROLS: a declaration decides, and a self-describing word alone still reads.
    assert resolve_favourable_label(lone, "y", {"y": 1})[1] == "declared"
    assert resolve_favourable_label(["approved"], "y")[:2] == (
        "approved",
        "assumed: 'approved' is favourable",
    )


def test_the_betting_monitor_publishes_no_rate_for_an_undeclared_lone_code():
    from vfairness.operations.monitoring.betting import betting_fairness_audit

    rng = np.random.default_rng(0)
    n = 2000
    g = np.where(rng.random(n) < 0.5, "A", "B")
    df = pd.DataFrame({"g": g, "d": np.ones(n, dtype=int)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lone = betting_fairness_audit(df, "g", metric="selection_rate", decision="d")
        declared = betting_fairness_audit(
            df, "g", metric="selection_rate", decision="d", favourable_value=1
        )
    assert lone["status"] == "could_not_check" and lone["comparisons"] == []
    assert declared["status"] == "measured"
    assert declared["direction_basis"] == "declared"
    assert declared["comparisons"]
    for comparison in declared["comparisons"]:
        assert comparison["rate_group"] == pytest.approx(1.0)
        assert comparison["rate_reference"] == pytest.approx(1.0)


def _rank_frame(outcome_dtype):
    rng = np.random.default_rng(1)
    n = 600
    a = np.where(rng.random(n) < 0.5, "F", "M")
    y = rng.random(n) < np.where(a == "F", 0.3, 0.6)
    return pd.DataFrame({"a": a, "y": y.astype(outcome_dtype)}), a, y


@pytest.mark.parametrize(
    "outcome_dtype,favourable", [(bool, 1), (int, True), (bool, True), (int, 1), (float, 1)]
)
def test_rank_intervals_reads_a_boolean_outcome_under_a_numeric_declaration(
    outcome_dtype, favourable
):
    """Measured before the fix: a bool outcome with favourable_value=1 was read as
    unfavourable in every row and both findings came back not_rankable with "the
    same outcome in every row", for groups selected at about 30% and 60%."""
    from vfairness.preprocessing.bias_detection.rank_intervals import rank_intervals

    df, a, y = _rank_frame(outcome_dtype)
    findings = [
        {"attribute": "a", "outcome": "y", "group": g, "reference": r}
        | {"favourable_value": favourable, "id": g}
        for g, r in (("F", "M"), ("M", "F"))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = rank_intervals(df, findings, n_boot=200, measure="difference")
    by_id = {f["id"]: f for f in out["findings"]}
    gap = y[a == "M"].mean() - y[a == "F"].mean()  # recomputed from the rows
    assert gap == pytest.approx(0.27, abs=0.05)
    assert by_id["F"]["status"] == "measured"
    assert by_id["F"]["estimate"] == pytest.approx(gap, abs=1e-9)
    assert by_id["M"]["estimate"] == pytest.approx(-gap, abs=1e-9)


@pytest.mark.parametrize("bad", ["denied", ["y", "denied"], pd.Series({"y": "denied"}), 0])
def test_a_favourable_values_that_is_not_a_mapping_is_refused_not_ignored(bad):
    """Measured before the fix: favourable_values="denied" was read as no
    declaration, so the direction fell back to the word list and "approved" was
    named favourable: the caller's statement inverted, under an "assumed" basis."""
    label, basis, reason = resolve_favourable_label(["approved", "denied"], "y", bad)
    assert (label, basis) == (None, None)
    assert "must map each outcome column" in reason
    # CONTROLS: a mapping is read, and no declaration still falls back to the word.
    assert resolve_favourable_label(["approved", "denied"], "y", {"y": "denied"})[:2] == (
        "denied",
        "declared",
    )
    assert resolve_favourable_label(["approved", "denied"], "y", None)[0] == "approved"


def test_model_error_by_group_refuses_a_bare_label_and_reads_a_mapping():
    from vfairness.preprocessing.bias_detection.model_error import model_error_by_group

    rng = np.random.default_rng(0)
    n = 400
    g = np.where(rng.random(n) < 0.5, "A", "B")
    lab = np.where(rng.random(n) < np.where(g == "A", 0.6, 0.3), "approved", "denied")
    df = pd.DataFrame({"g": g, "y": lab, "p": lab})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bare = model_error_by_group(df, ["g"], "y", "p", favourable_values="denied")
        mapped = model_error_by_group(
            df, ["g"], "y", "p", favourable_values={"y": "denied", "p": "denied"}
        )
    assert bare["status"] == "could_not_check"
    assert "must map each outcome column" in bare["reason"]
    assert mapped["status"] == "measured"
    assert mapped["favourable"]["y"] == {"value": "denied", "direction_basis": "declared"}


@pytest.mark.parametrize(
    "absent", [None, float("nan"), np.nan, np.float64("nan"), pd.NA, pd.NaT], ids=repr
)
def test_no_value_is_not_a_declaration(absent):
    assert favourable_value_for({"y": absent}, "y") == (False, None)
    # A NaN declaration on a text column holding the spelling "nan" coded those
    # rows as the favourable outcome, declared, with approved and denied both 0.
    series = pd.Series(["approved", "denied", "nan", "approved", "nan"])
    inputs = {"decision_labels": {"favourable_values": {"y": absent}}}
    coded, record, refusal = code_decision_column(series, "y", inputs, "positive_favorable")
    assert coded is None and record is None
    assert "cannot tell which outcome is favourable" in refusal


@pytest.mark.parametrize("given", [0, False, "", "nan", "approved"], ids=repr)
def test_a_real_value_is_a_declaration(given):
    assert favourable_value_for({"y": given}, "y") == (True, given)


def test_a_real_declaration_still_codes_the_column():
    series = pd.Series(["approved", "denied", "nan", "approved", "nan"])
    inputs = {"decision_labels": {"favourable_values": {"y": "approved"}}}
    coded, record, refusal = code_decision_column(series, "y", inputs, "positive_favorable")
    assert refusal is None
    assert coded.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]
    assert record["declared"] is True


def _continuous_frame():
    rng = np.random.default_rng(0)
    n = 400
    g = np.where(rng.random(n) < 0.5, "A", "B")
    return pd.DataFrame({"g": g, "score": rng.normal(np.where(g == "A", 1.0, 0.0), 1.0)})


def _score_direction(higher_is_favourable):
    from vfairness.preprocessing.bias_detection.statistical import (
        analyze_statistical_disparities,
    )

    df = _continuous_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = analyze_statistical_disparities(
            df,
            ["g"],
            outcome_columns=["score"],
            feature_columns=[],
            include_quality_analysis=False,
            include_intersectional=False,
            higher_is_favourable=higher_is_favourable,
        )
    (r,) = [x for x in results if x.feature == "score"]
    means = df.groupby("g")["score"].mean()
    return r, means


@pytest.mark.parametrize("given", [float("nan"), pd.NA, "False", "True", "no", 0.5], ids=repr)
def test_higher_is_favourable_needs_a_truth_value(given):
    """Measured before the fix: {score: nan} and {score: "False"} both came back
    direction_basis 'declared' with the higher-mean group A named privileged."""
    r, _means = _score_direction({"score": given})
    assert r.direction_basis is None
    assert r.privileged_group is None and r.disadvantaged_group is None


@pytest.mark.parametrize(
    "given,higher_better",
    [(True, True), (False, False), (np.bool_(False), False), (1, True), (0, False)],
)
def test_a_truth_value_still_names_the_group(given, higher_better):
    r, means = _score_direction({"score": given})
    top, bottom = means.idxmax(), means.idxmin()  # A by construction, read off the rows
    assert r.direction_basis == "declared"
    expected = (top, bottom) if higher_better else (bottom, top)
    assert (r.privileged_group, r.disadvantaged_group) == expected


# ========================================================================= egress


@pytest.fixture
def vhost(monkeypatch):
    """A loopback server behind a fake resolver; records every hit and every dial."""
    state: dict = {"routes": {}, "hits": [], "dialled": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def _serve(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            state["hits"].append(
                {"host": self.headers.get("Host"), "path": self.path, "body": body}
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
    table = {"front.example": _PUBLIC_IP, "other.example": _OTHER_IP}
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


def test_a_refused_hop_in_a_chain_names_the_origin_that_issued_it(vhost):
    """Measured before the fix: front -> other -> metadata raised "a redirect from
    http://front.example:<port> was not followed", although front's redirect was
    followed and other.example's was the one refused."""
    port = vhost["port"]
    vhost["routes"][("front.example", "/s")] = (
        302,
        {"Location": f"http://other.example:{port}/b"},
        b"",
    )
    vhost["routes"][("other.example", "/b")] = (302, {"Location": "http://169.254.169.254/x"}, b"")
    with pytest.raises(RedirectRefusedError) as caught:
        guarded_post(vhost["base"] + "/s", allow_http=True, json={}, timeout=5)
    assert f"from http://other.example:{port} was not followed" in str(caught.value)
    assert isinstance(caught.value.__cause__, SSRFError)
    assert [h["path"] for h in vhost["hits"]] == ["/s", "/b"]
    assert vhost["dialled"] == [_PUBLIC_IP, _OTHER_IP]
    # CONTROL: a one-hop refusal still names the origin the caller named.
    vhost["hits"].clear()
    vhost["routes"][("front.example", "/s")] = (302, {"Location": "http://169.254.169.254/x"}, b"")
    with pytest.raises(RedirectRefusedError) as one:
        guarded_post(vhost["base"] + "/s", allow_http=True, json={}, timeout=5)
    assert f"from http://front.example:{port} was not followed" in str(one.value)
    # CONTROL: a chain of permitted hops is followed to the end.
    vhost["routes"][("other.example", "/b")] = (200, {}, b'{"end": 1}')
    vhost["routes"][("front.example", "/s")] = (
        302,
        {"Location": f"http://other.example:{port}/b"},
        b"",
    )
    assert guarded_post(vhost["base"] + "/s", allow_http=True, json={}, timeout=5).json() == {
        "end": 1
    }


def _old_requests_get_connection(adapter, url):
    """Call get_connection as requests before 2.32 did; 2.32+ warns that it is deprecated."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return adapter.get_connection(url)


def test_get_connection_dials_the_vetted_ip_on_the_pre_2_32_path(vhost):
    """requests >= 2.32 never calls get_connection, so it is exercised directly:
    the pool it returns is keyed on the vetted IP, a request sent through it the
    way requests < 2.32 did reaches the vetted IP with the hostname as Host, and
    any other host is refused before a pool exists."""
    port = vhost["port"]
    adapter = PinnedIPAdapter("front.example", _PUBLIC_IP, tls=False)
    pool = _old_requests_get_connection(adapter, f"http://front.example:{port}/x")
    assert (pool.host, pool.port) == (_PUBLIC_IP, port)
    reply = pool.urlopen("GET", "/x", headers={"Host": f"front.example:{port}"}, retries=False)
    assert reply.status == 200
    assert vhost["dialled"] == [_PUBLIC_IP]
    assert vhost["hits"][0]["host"] == f"front.example:{port}"
    # HTTPS: the pool dials the IP while SNI and the certificate check keep the name.
    tls = _old_requests_get_connection(
        PinnedIPAdapter("front.example", _PUBLIC_IP, tls=True), "https://front.example/x"
    )
    assert (tls.host, tls.port) == (_PUBLIC_IP, 443)
    assert tls.conn_kw.get("server_hostname") == "front.example"
    assert tls.assert_hostname == "front.example"
    # An IPv6 pin is a valid pool host, with and without an explicit port.
    v6 = PinnedIPAdapter("v6.example", _PUBLIC_V6, tls=False)
    assert _old_requests_get_connection(v6, f"http://v6.example:{port}/x").host == _PUBLIC_V6
    assert _old_requests_get_connection(v6, "http://v6.example/x").port == 80
    with pytest.raises(SSRFError):
        _old_requests_get_connection(adapter, f"http://other.example:{port}/x")
    assert vhost["dialled"] == [_PUBLIC_IP]


def test_the_pool_key_dials_the_vetted_ip_and_refuses_another_host():
    adapter = PinnedIPAdapter("front.example", _PUBLIC_IP, tls=True)

    def key(url):
        return adapter.build_connection_pool_key_attributes(
            requests.Request("GET", url).prepare(), True
        )[0]

    assert key("https://front.example/x") == {"scheme": "https", "host": _PUBLIC_IP, "port": None}
    assert key("https://front.example:8443/x")["port"] == 8443
    assert key("https://FRONT.example/x")["host"] == _PUBLIC_IP  # hostnames are case-blind
    with pytest.raises(SSRFError, match="refused rather than dialled"):
        key("https://other.example/x")


def test_the_two_exception_types_say_what_happened():
    """What each carries, read off a real raise: neither is a measurement."""
    too_large = requests.Response()
    too_large.status_code = 200
    from vfairness.net.egress import ResponseTooLargeError

    err = ResponseTooLargeError("over the cap", response=too_large)
    assert err.response is too_large and isinstance(err, requests.RequestException)
    assert not isinstance(err, SSRFError)  # it was dialled: never "nothing was sent"
    refused = RedirectRefusedError("a 307 redirect was not followed")
    assert isinstance(refused, SSRFError) and not isinstance(refused, requests.RequestException)
    assert str(refused) == "a 307 redirect was not followed"
