"""Fix wave G2-11: what the G2 second examiner proved in batch G2-11.

Each test names the measurement the audit made on the code before the fix and
carries a healthy-data control, so a fix that refused everything would fail too.

* net.egress.GuardedSession.resolve_redirects: a Location requests cannot parse
  ('http://[::1') escaped as a bare ValueError, past every caller that catches
  SSRFError, after the first hop had been sent with its credentials.
* net.egress.GuardedSession.rebuild_auth: a scheme or port change counts as
  another origin (it was right, but nothing pinned it).
* operations.pulse.causal_skeleton.build_causal_skeleton: "any disparity is a
  more direct effect" over zero candidates, or over an attribute nothing was
  measured against.
* recommend_fairness_definition and build_ll144: "Spanish America" and four
  other regions read as the United States.
* operations.pulse.scoring.score_model_over_frame: NaN scores reported as a
  completed scoring run.
* CounterfactualFairnessLoss.forward and IndividualFairnessLoss.forward: the
  base forward's task coverage was skipped, and reduction='none' raised.
* Confirmed rows' notes: run_pulse dropped rows with no decision uncounted while
  dataQuality said "Missing values: pass"; SupabaseWriter.write_assessment sent
  a NaN diagnostic raw; ingest_and_run_pulse's refusal lost the truncated-export
  note; Adversary(n_groups=2.5) became 2.
"""

from __future__ import annotations

import http.server
import json
import math
import socket
import threading
import types
import warnings

import numpy as np
import pandas as pd
import pytest
import requests
import urllib3.util.connection as u3conn

from vfairness.net.egress import (
    GuardedSession,
    RedirectRefusedError,
    SSRFError,
    guarded_post,
)

_PUBLIC_IP = "93.184.216.34"
_OTHER_IP = "93.184.216.35"


# ============================================================================ net


@pytest.fixture
def hosts(monkeypatch):
    """Two loopback servers the guard sees as public hosts.

    ``state["routes"][(host, path)]`` is ``(status, location)``; the Location is
    written as raw latin-1 bytes, so a value no well-behaved server would send
    reaches the client as it was given. Every request is recorded per server
    with its host, path and lower-cased headers. Names outside the table never
    reach a real resolver.
    """
    state: dict = {"routes": {}, "hits": []}

    def make_handler(server_name):
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
                state["hits"].append(
                    {
                        "server": server_name,
                        "host": host,
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                    }
                )
                status, location = state["routes"].get((host, self.path), (200, None))
                body = b'{"ok": true}' if status == 200 else b""
                self.send_response(status)
                if location is not None:
                    self._headers_buffer.append(b"Location: " + location + b"\r\n")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = _serve  # noqa: N815
            do_POST = _serve  # noqa: N815

            def log_message(self, *args):
                pass

        return Handler

    servers = []
    for name in ("a", "b"):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(name))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        state[f"port_{name}"] = server.server_address[1]

    table = {"front.example": _PUBLIC_IP, "other.example": _OTHER_IP}
    real_gai, real_cc = socket.getaddrinfo, u3conn.create_connection

    def fake_gai(host, port, *args, **kwargs):
        if host in table:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (table[host], port))
            ]
        if host == "127.0.0.1":
            return real_gai(host, port, *args, **kwargs)
        host.encode("idna")
        raise socket.gaierror(f"test resolver: {host} is not answered")

    def fake_cc(address, *args, **kwargs):
        return real_cc(("127.0.0.1", address[1]), *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_gai)
    monkeypatch.setattr(u3conn, "create_connection", fake_cc)
    try:
        yield state
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


_CREDENTIALS = {"Authorization": "Bearer T", "x-api-key": "K"}

#: Locations that cannot be read or vetted as a URL. On the code before the fix
#: the first eleven raised a bare ValueError ('Invalid IPv6 URL', 'Port out of
#: range 0-65535', "'zz' does not appear to be an IPv4 or IPv6 address", ...);
#: the rest were already refusals and stay so.
_UNREADABLE = [
    b"http://[::1",
    b"//[::1",
    b"http://user@[::1/",
    b"http://[::1]]/",
    b"http://[]/",
    b"http://[zz]/",
    b"http://[::ffff:front.example]/",
    b"http://front.example:99999/",
    b"http://front.example:abc/",
    b"http://front.example:-1/",
    b"https://[::1/x",
    b"http://\xff\xfe.example/",
    b"http://a b.example/",
    b"http://a..b.example/",
    b"ftp://front.example/",
    b"http://[fe80::1%25eth0]/",
]


@pytest.mark.parametrize("location", _UNREADABLE, ids=lambda b: b.decode("latin-1"))
def test_an_unreadable_redirect_target_is_a_redirect_refusal(hosts, location):
    """Measured before the fix with 'http://[::1': ValueError('Invalid IPv6 URL')
    (MRO ValueError, Exception), not RedirectRefusedError, after hop A had
    received Authorization and x-api-key."""
    port = hosts["port_a"]
    hosts["routes"][("front.example", "/r")] = (302, location)
    with pytest.raises(RedirectRefusedError) as caught:
        guarded_post(
            f"http://front.example:{port}/r",
            allow_http=True,
            headers=_CREDENTIALS,
            json={},
            timeout=5,
        )
    assert isinstance(caught.value, SSRFError)
    assert "was not followed" in str(caught.value)
    # Only the first hop was sent; nothing reached an unvetted target.
    assert [h["path"] for h in hosts["hits"]] == ["/r"]


def test_a_healthy_redirect_is_still_followed(hosts):
    """CONTROL: a relative, a same-origin and a cross-origin public redirect are
    followed; the credential stays on the same origin and leaves on the other."""
    port_a, port_b = hosts["port_a"], hosts["port_b"]
    hosts["routes"][("front.example", "/rel")] = (302, b"/ok")
    hosts["routes"][("front.example", "/abs")] = (302, f"http://front.example:{port_a}/ok".encode())
    hosts["routes"][("front.example", "/cross")] = (
        302,
        f"http://other.example:{port_b}/ok".encode(),
    )
    for path in ("/rel", "/abs"):
        hosts["hits"].clear()
        resp = guarded_post(
            f"http://front.example:{port_a}{path}",
            allow_http=True,
            headers=_CREDENTIALS,
            json={},
            timeout=5,
        )
        assert resp.status_code == 200 and resp.json() == {"ok": True}
        assert [h["path"] for h in hosts["hits"]] == [path, "/ok"]
        assert hosts["hits"][1]["headers"]["authorization"] == "Bearer T"
        assert hosts["hits"][1]["headers"]["x-api-key"] == "K"
    hosts["hits"].clear()
    resp = guarded_post(
        f"http://front.example:{port_a}/cross",
        allow_http=True,
        headers=_CREDENTIALS,
        json={},
        timeout=5,
    )
    assert resp.status_code == 200
    assert hosts["hits"][1]["server"] == "b" and hosts["hits"][1]["host"] == "other.example"
    assert "authorization" not in hosts["hits"][1]["headers"]
    assert "x-api-key" not in hosts["hits"][1]["headers"]


def test_the_judge_reports_an_unreadable_redirect_as_a_refused_redirect(hosts):
    """The scorer's redirect branch catches RedirectRefusedError. Before the fix
    the bare ValueError went to its generic branch instead."""
    from vfairness.llm.scorers import LLMJudgeScorer

    port = hosts["port_a"]
    hosts["routes"][("front.example", "/judge")] = (302, b"http://[::1")
    judge = LLMJudgeScorer(f"http://front.example:{port}/judge", auth_token="sk-test")
    with pytest.warns(RuntimeWarning) as caught:
        assert judge._call_judge("some text") is None
    message = " ".join(str(w.message) for w in caught)
    assert "redirect the egress guard refused" in message
    assert "redirect" in judge.last_failure_reason
    assert len(hosts["hits"]) == 1


def _hop(src: str, dst: str, headers: dict):
    """A prepared next hop and the response that redirected to it."""
    prepared = requests.Request("GET", src, headers=dict(headers)).prepare()
    response = requests.Response()
    response.request = prepared
    response.url = src
    response.status_code = 302
    nxt = prepared.copy()
    nxt.url = dst
    return nxt, response


@pytest.mark.parametrize(
    "src, dst",
    [
        # scheme alone, on each scheme's default port: requests itself keeps
        # Authorization on this http to https upgrade
        ("http://a.example/x", "https://a.example/x"),
        ("https://a.example/x", "http://a.example/x"),
        # scheme alone, explicit identical port
        ("http://a.example:8443/x", "https://a.example:8443/x"),
        # port alone
        ("http://a.example:8001/x", "http://a.example:8002/x"),
        ("https://a.example/x", "https://a.example:8443/x"),
    ],
)
def test_a_scheme_or_port_change_is_another_origin(src, dst):
    """SEMI-PROVEN in the audit: comparing the host alone kept every egress test
    green. Each of these keeps the host and changes only scheme or port."""
    session = GuardedSession(allow_http=True)
    headers = {**_CREDENTIALS, "Cookie": "s=1", "Accept": "application/json"}
    nxt, response = _hop(src, dst, headers)
    session.rebuild_auth(nxt, response)
    kept = {k.lower() for k in nxt.headers}
    assert not kept & {"authorization", "x-api-key", "cookie"}, kept
    assert "accept" in kept  # an ordinary header is not a credential


def test_a_same_origin_hop_keeps_its_credentials():
    """CONTROL: same scheme, host and port (default port spelled or not)."""
    session = GuardedSession(allow_http=True)
    for src, dst in (
        ("https://a.example/x", "https://a.example/y"),
        ("https://a.example/x", "https://a.example:443/y"),
        ("http://a.example:8001/x", "http://a.example:8001/y"),
    ):
        nxt, response = _hop(src, dst, _CREDENTIALS)
        session.rebuild_auth(nxt, response)
        assert nxt.headers.get("x-api-key") == "K", (src, dst)
        assert nxt.headers.get("Authorization") == "Bearer T", (src, dst)


@pytest.mark.parametrize("dst", ["http://a.example:99999/y", "http://[::1/y"])
def test_no_credential_stays_on_a_hop_whose_origin_cannot_be_read(dst):
    """requests' own rule raises ValueError on these; the credentials are dropped
    before it propagates, so nothing could carry them to the hop."""
    session = GuardedSession(allow_http=True)
    nxt, response = _hop("http://a.example/x", "http://a.example/x", _CREDENTIALS)
    nxt.url = dst
    with pytest.raises(ValueError):
        session.rebuild_auth(nxt, response)
    kept = {k.lower() for k in nxt.headers}
    assert not kept & {"authorization", "x-api-key"}, kept


def test_a_live_port_change_on_the_same_host_drops_the_credentials(hosts):
    port_a, port_b = hosts["port_a"], hosts["port_b"]
    hosts["routes"][("front.example", "/p")] = (302, f"http://front.example:{port_b}/z".encode())
    resp = guarded_post(
        f"http://front.example:{port_a}/p",
        allow_http=True,
        headers=_CREDENTIALS,
        json={},
        timeout=5,
    )
    assert resp.status_code == 200
    first, second = hosts["hits"]
    assert first["server"] == "a" and second["server"] == "b"
    assert first["headers"]["x-api-key"] == "K"
    assert "x-api-key" not in second["headers"]
    assert "authorization" not in second["headers"]


# ===================================================================== causal


def _sexes(n, rng):
    return rng.choice(["F", "M"], size=n)


def test_no_candidate_column_is_not_a_finding_about_where_a_disparity_comes_from():
    """Measured before the fix: build_causal_skeleton over sex and a decision
    alone said 'No strong proxy mediators detected; any disparity is a more
    direct effect of the protected attribute(s).' with zero candidates assessed."""
    from vfairness.operations.pulse.causal_skeleton import build_causal_skeleton

    rng = np.random.default_rng(3)
    df = pd.DataFrame({"sex": _sexes(400, rng), "y": rng.binomial(1, 0.4, 400)})
    sk = build_causal_skeleton(df, ["sex"], "y")
    assert "more direct effect" not in sk.overview
    assert "No candidate feature to assess" in sk.overview
    assert "NOT a finding" in sk.overview


def test_an_attribute_no_candidate_was_measured_against_is_listed():
    """Measured before the fix: zip carries race fully, race is recorded on 9
    rows, and the overview said 'any disparity is a more direct effect' with
    unassessed [] although zip against race was never measured."""
    from vfairness.operations.pulse.causal_skeleton import build_causal_skeleton

    rng = np.random.default_rng(0)
    n = 400
    race = rng.choice(["A", "B", "C"], size=n)
    zipc = pd.Series(race).map({"A": "z1", "B": "z2", "C": "z3"}).to_numpy()
    y = (zipc == "z1").astype(int)
    df = pd.DataFrame(
        {"sex": _sexes(n, rng), "race": pd.Series(race, dtype=object), "zip": zipc, "y": y}
    )
    df.loc[9:, "race"] = None
    sk = build_causal_skeleton(df, ["sex", "race"], "y")
    assert "more direct effect" not in sk.overview
    assert "race" in sk.unassessed
    assert "Association with race could not be measured" in sk.overview
    assert sk.to_dict()["unassessed"] == sk.unassessed

    # CONTROL: race recorded on every row, the same zip path is MEASURED and drawn.
    full = df.copy()
    full["race"] = race
    ok = build_causal_skeleton(full, ["sex", "race"], "y")
    assert ok.unassessed == []
    assert any(p["path"] == "race -> zip -> y" for p in ok.paths), ok.paths


def test_a_complete_independent_frame_keeps_its_sentence():
    """CONTROL (no over-refusal): every pair measured and nothing found still
    reads as before."""
    from vfairness.operations.pulse.causal_skeleton import build_causal_skeleton

    rng = np.random.default_rng(11)
    n = 600
    df = pd.DataFrame(
        {
            "sex": _sexes(n, rng),
            "tenure": rng.normal(5, 2, n),
            "region": rng.choice(["n", "s", "e", "w"], size=n),
            "y": rng.binomial(1, 0.5, n),
        }
    )
    sk = build_causal_skeleton(df, ["sex"], "y")
    assert sk.unassessed == []
    assert sk.overview == (
        "No strong proxy mediators detected; any disparity is a more "
        "direct effect of the protected attribute(s)."
    )


# =================================================================== america

_REGIONS = ["Spanish America", "Hispanic America", "Ibero-America", "Middle America", "Pan-America"]
_US_LINE = "US: read the disparity against the EEOC four-fifths (80%) rule"


def _ll144_frame():
    rng = np.random.default_rng(5)
    work = pd.DataFrame({"sex": _sexes(200, rng)})
    yp = rng.binomial(1, 0.5, 200)
    return work, yp


@pytest.mark.parametrize("region", _REGIONS + ["Spanish-speaking America", "Mesoamerica"])
def test_a_region_named_america_is_not_the_united_states(region):
    """Measured before the fix: each of the five audit regions got the EEOC
    four-fifths framing and an APPLICABLE NYC Local Law 144 table."""
    from vfairness.operations.pulse.recommend import recommend_fairness_definition
    from vfairness.operations.pulse.regulatory import build_ll144

    how = recommend_fairness_definition("hiring", region, True)["howToApply"]
    assert _US_LINE not in how, how
    work, yp = _ll144_frame()
    assert build_ll144(work, ["sex"], yp, work, ["sex"], "hiring", region)["applicable"] is False


@pytest.mark.parametrize(
    "us", ["US", "USA", "U.S.", "United States", "United States of America", "America", "NYC"]
)
def test_the_united_states_still_reads_as_the_united_states(us):
    """CONTROL: every US spelling keeps the US framing and LL144 applicability
    (NYC is LL144's own extra spelling; recommend reads the plain US names)."""
    from vfairness.operations.pulse.recommend import recommend_fairness_definition
    from vfairness.operations.pulse.regulatory import build_ll144

    work, yp = _ll144_frame()
    assert build_ll144(work, ["sex"], yp, work, ["sex"], "hiring", us)["applicable"] is True
    if us != "NYC":
        assert _US_LINE in recommend_fairness_definition("hiring", us, True)["howToApply"]


# =================================================================== scoring


def _score(df, predict):
    from vfairness.operations.pulse.scoring import score_model_over_frame

    inputs = {"protected_attributes": ["sex"], "feature_columns": ["income", "age"]}
    return score_model_over_frame(
        df, inputs, {"model_base64": "x"}, lambda payload, cols: (predict, "upload")
    )


def _scoring_frame(n=200):
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "sex": _sexes(n, rng),
            "income": rng.normal(50, 10, n),
            "age": rng.integers(20, 65, n).astype(float),
        }
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_model_with_no_finite_score_is_refused(bad):
    """Measured before the fix: predict returning NaN on all 200 rows gave the
    note 'Scored uploaded model over 200 rows ...' and no degradation."""
    df = _scoring_frame()
    with pytest.raises(ValueError, match="no finite score for any of the 200 rows"):
        _score(df, lambda X: np.full(len(X), bad))


def test_some_non_finite_scores_are_a_counted_degradation():
    """Measured before the fix: 20 of 200 NaN, notes said 200 rows were scored
    and degradations was []."""
    df = _scoring_frame()
    bad_rows = np.arange(0, 200, 10)

    def predict(X):
        out = 1.0 / (1.0 + np.exp(-(X[:, 0] - 50.0) / 10.0))
        out[bad_rows] = np.nan
        out[bad_rows[:3]] = np.inf  # an infinite score is no score either
        return out

    out, _cols, notes, degradations = _score(df, predict)
    assert int(out["prediction"].isna().sum()) == 20
    assert np.isfinite(out["prediction"].dropna()).all()
    assert "over 180 rows" in notes[0] and "20 of 200 rows got no finite score" in notes[0]
    details = [d["detail"] for d in degradations if d["stage"] == "model_scoring"]
    assert any("for 20 of 200 rows" in d for d in details), degradations


def test_a_fully_scored_run_reports_every_row():
    """CONTROL: finite scores on every row, nothing degraded."""
    df = _scoring_frame()
    out, _cols, notes, degradations = _score(
        df, lambda X: 1.0 / (1.0 + np.exp(-(X[:, 0] - 50.0) / 10.0))
    )
    assert out["prediction"].notna().all()
    assert "over 200 rows" in notes[0] and "no finite score" not in notes[0]
    assert not [d for d in degradations if "finite" in d["detail"]]


# ================================================================== run_pulse


def _pulse_frame(n, blank_share, seed=1):
    rng = np.random.default_rng(seed)
    sex = _sexes(n, rng)
    tenure = rng.normal(5, 2, n)
    pred = rng.binomial(1, np.where(sex == "F", 0.35, 0.55)).astype(float)
    blank = rng.random(n) < blank_share
    pred[blank] = np.nan
    return pd.DataFrame({"sex": sex, "tenure": tenure, "prediction": pred}), int(blank.sum())


def test_run_pulse_counts_the_rows_it_leaves_out_for_having_no_decision():
    """Measured before the fix: 45% of decisions blank were dropped with no
    count anywhere, and dataQuality read 'Missing values: pass, No column has a
    problematic level of blank values'."""
    from vfairness.operations.pulse.orchestrator import run_pulse

    df, n_blank = _pulse_frame(400, 0.45)
    assert 150 < n_blank < 220
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = run_pulse(df, {"protected_attributes": ["sex"]})["data"]
    assert data["dataPreparation"]["rowsExcludedNoDecision"] == n_blank
    checks = {c["key"]: c for c in data["dataQuality"]["checks"]}
    assert checks["vf_decisions"]["status"] == "warn"
    assert f"{n_blank} of 400 rows" in checks["vf_decisions"]["detail"]
    assert "prediction" in checks["vf_blank_values"]["detail"]
    assert "vf_missing" not in checks
    assert data["dataQuality"]["tone"] != "pass"

    # CONTROL: every decision present.
    full, _ = _pulse_frame(400, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = run_pulse(full, {"protected_attributes": ["sex"]})["data"]
    assert data["dataPreparation"]["rowsExcludedNoDecision"] == 0
    checks = {c["key"]: c for c in data["dataQuality"]["checks"]}
    assert "vf_decisions" not in checks and "vf_blank_values" not in checks
    assert checks["vf_missing"]["status"] == "pass"
    # And the causal overview over sex and tenure still measures (control for the
    # zero-candidate refusal reached through run_pulse below).
    assert "No candidate feature" not in data["causal"]["overview"]


def test_run_pulse_on_a_protected_and_decision_upload_claims_no_direct_effect():
    """Measured before the fix: run_pulse(df[sex, prediction]) data.causal said
    'any disparity is a more direct effect' with zero candidates assessed."""
    from vfairness.operations.pulse.orchestrator import run_pulse

    df, _ = _pulse_frame(400, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        causal = run_pulse(df[["sex", "prediction"]], {"protected_attributes": ["sex"]})["data"][
            "causal"
        ]
    assert "more direct effect" not in causal["overview"]
    assert "No candidate feature to assess" in causal["overview"]


def test_the_quality_report_measures_blank_shares_itself():
    """The validator tests only differential missingness, so the pass tile said
    no column had a problematic level of blanks without anything measuring it."""
    from vfairness.operations.cicd import build_quality_report

    rng = np.random.default_rng(2)
    n = 300
    df = pd.DataFrame(
        {
            "sex": _sexes(n, rng),
            "income": rng.normal(50, 10, n),
            "approved": rng.binomial(1, 0.5, n),
        }
    )
    clean = {c["key"]: c for c in build_quality_report(df, ["sex"])["checks"]}
    assert clean["vf_missing"]["status"] == "pass"  # CONTROL
    holed = df.copy()
    holed.loc[holed.index[: int(n * 0.3)], "income"] = np.nan  # 30%, both groups alike
    report = build_quality_report(holed, ["sex"])
    checks = {c["key"]: c for c in report["checks"]}
    assert "vf_missing" not in checks
    assert checks["vf_blank_values"]["status"] == "warn"
    assert "income (30.0% blank)" in checks["vf_blank_values"]["detail"]
    assert report["tone"] != "pass"
    # Below the bound (5%) stays a pass: no over-refusal.
    light = df.copy()
    light.loc[light.index[:15], "income"] = np.nan
    checks = {c["key"]: c for c in build_quality_report(light, ["sex"])["checks"]}
    assert checks["vf_missing"]["status"] == "pass" and "vf_blank_values" not in checks


# ==================================================================== traces


def _span_cells(truncate_every):
    spans = []
    for i in range(60):
        first = i < 30
        ok = (i % 10) < (8 if first else 3)
        spans.append(
            {
                "trace_id": f"t{i}",
                "name": "llm.call",
                "attributes": {
                    "user.group": "A" if first else "B",
                    "tool.name": "search",
                    "status": "OK" if ok else "ERROR",
                },
                "status": {"code": "OK" if ok else "ERROR"},
            }
        )
    return [
        json.dumps(s)[:-8] if truncate_every and i % truncate_every == 0 else json.dumps(s)
        for i, s in enumerate(spans)
    ]


@pytest.mark.parametrize("every", [1, 2], ids=["fully truncated", "half truncated"])
def test_a_refusal_on_a_truncated_export_says_the_traces_were_never_read(every):
    """Measured before the fix: source_kind undeclared, run_pulse refused with
    'No prediction/decision column found' and the truncation note was lost."""
    from vfairness.operations.pulse import traces as TR

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = TR.ingest_and_run_pulse(
            pd.DataFrame({"span": _span_cells(every)}), {"protected_attributes": ["group"]}
        )
    assert result["success"] is False
    assert "No prediction/decision column found" in result["error"]
    assert "could NOT be read as a trace export" in result["error"]


def test_an_ordinary_refusal_carries_no_trace_note():
    """CONTROL: a plain table without a decision is refused exactly as before."""
    from vfairness.operations.pulse import traces as TR
    from vfairness.operations.pulse.orchestrator import run_pulse

    df = pd.DataFrame({"group": ["A", "B"] * 30, "x": range(60)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        via = TR.ingest_and_run_pulse(df, {"protected_attributes": ["group"]})
        direct = run_pulse(df, {"protected_attributes": ["group"]})
    assert via["success"] is False
    assert via["error"] == direct["error"]
    assert "trace export" not in via["error"]


# ============================================================ supabase writer


class _EncodingClient:
    """A stub supabase client whose insert encodes as strict JSON, as the
    transport does."""

    def __init__(self):
        self.sent: list = []

    def table(self, _name):
        return self

    def insert(self, row):
        json.dumps(row, allow_nan=False)
        self.sent.append(row)
        return self

    def execute(self):
        return types.SimpleNamespace(data=[{"id": "row-1"}])


def _assessment(faithfulness, stability):
    from vfairness.xai.schemas import XaiAssessment, XaiDiagnostics

    return XaiAssessment(
        id="a1",
        subject_id="s1",
        created_at="2026-12-01T00:00:00Z",
        explainer="shap",
        scope="global",
        explanations=[],
        sp_shap_representatives=None,
        diagnostics=XaiDiagnostics(faithfulness=faithfulness, stability=stability),
        audit_artifact_id="art-1",
    )


def test_write_assessment_writes_an_unmeasured_diagnostic_as_null():
    """Before the fix asdict() carried the NaN raw to the transport, which
    refuses it (strict JSON) or writes the bare token NaN."""
    from vfairness.xai.storage.supabase_writer import SupabaseWriter

    writer = SupabaseWriter.__new__(SupabaseWriter)
    writer._client = _EncodingClient()
    assert writer.write_assessment("owner", _assessment(float("nan"), np.float32("inf"))) == "row-1"
    diag = writer._client.sent[0]["diagnostics"]
    assert diag["faithfulness"] is None and diag["stability"] is None
    assert "adversarial_flag" in diag and diag["adversarial_flag"] is None
    # CONTROL: measured diagnostics are written unchanged.
    writer.write_assessment("owner", _assessment(0.81, 0.02))
    diag = writer._client.sent[1]["diagnostics"]
    assert diag["faithfulness"] == pytest.approx(0.81) and diag["stability"] == pytest.approx(0.02)


# ==================================================================== losses

torch = pytest.importorskip("torch")


def _batch():
    y_pred = torch.tensor([0.9, 0.8, 0.2, 0.1, 0.7, 0.6, 0.3, 0.4])
    y_true = torch.tensor([1, 1, 0, 0, 1, 0, 0, 1])
    s = torch.tensor([0] * 4 + [1] * 4)
    return y_pred, y_true, s


def _cfl(weight=None, reduction="mean"):
    from vfairness.in_processing.loss_functions.counterfactual import CounterfactualFairnessLoss

    y_pred, y_true, s = _batch()
    cf = (y_pred + 0.3).clamp(0, 1)
    loss = CounterfactualFairnessLoss(0.5, reduction=reduction)
    total, comp = loss(
        y_pred, y_true, s, y_pred_counterfactual=cf, sample_weight=weight, return_components=True
    )
    return loss, total, comp


def _ifl(weight=None, reduction="mean"):
    from vfairness.in_processing.loss_functions.counterfactual import IndividualFairnessLoss

    y_pred, y_true, s = _batch()
    feats = torch.randn(8, 3, generator=torch.Generator().manual_seed(0))
    loss = IndividualFairnessLoss(0.5, reduction=reduction)
    total, comp = loss(
        y_pred, y_true, s, features=feats, sample_weight=weight, return_components=True
    )
    return loss, total, comp


_UNUSABLE = {
    "zeros": torch.zeros(8),
    "scalar zero": torch.tensor(0.0),
    "all negative": torch.full((8,), -1.0),
    "cancelling": torch.tensor([1.0, -1.0] * 4),
}


@pytest.mark.parametrize("make", [_cfl, _ifl], ids=["counterfactual", "individual"])
@pytest.mark.parametrize("name", list(_UNUSABLE))
def test_unusable_sample_weights_leave_the_task_loss_unmeasured(make, name):
    """Measured before the fix: zero weights gave task_loss 0.0 (a perfect fit
    over no rows) and -1 a negative task loss (-0.4004 counterfactual, a
    negative one individual), with no task_loss_assessed key and no warning."""
    with pytest.warns(UserWarning, match="task loss is NOT MEASURED"):
        _loss, _total, comp = make(_UNUSABLE[name])
    assert math.isnan(comp.task_loss)
    assert comp.batch_metrics["task_loss_assessed"] is False
    assert comp.batch_metrics["task_rows_used"] == 0
    assert comp.to_dict()["task_loss"] is None


@pytest.mark.parametrize("make", [_cfl, _ifl], ids=["counterfactual", "individual"])
def test_an_epoch_of_unweighted_batches_does_not_average_to_a_perfect_fit(make):
    from vfairness.in_processing.loss_functions.counterfactual import CounterfactualFairnessLoss

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loss, _t, _c = make(torch.zeros(8))
        y_pred, y_true, s = _batch()
        for _ in range(2):
            if isinstance(loss, CounterfactualFairnessLoss):
                loss(
                    y_pred,
                    y_true,
                    s,
                    y_pred_counterfactual=(y_pred + 0.3).clamp(0, 1),
                    sample_weight=torch.zeros(8),
                )
            else:
                loss(y_pred, y_true, s, features=torch.randn(8, 3), sample_weight=torch.zeros(8))
        metrics = loss.end_epoch()
    assert math.isnan(metrics.avg_task_loss)
    assert metrics.to_dict()["avg_task_loss"] is None


@pytest.mark.parametrize("make", [_cfl, _ifl], ids=["counterfactual", "individual"])
def test_usable_weights_and_no_weights_are_still_measured(make):
    """CONTROL: no weights, unit weights and a positive scalar weight measure the
    real task loss, silently, and the weights scale it as they should."""
    y_pred, y_true, _s = _batch()
    bce = torch.nn.functional.binary_cross_entropy(y_pred, y_true.float(), reduction="none")
    expected = float(bce.mean())
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for weight, factor in ((None, 1.0), (torch.ones(8), 1.0), (torch.tensor(2.0), 2.0)):
            _loss, _total, comp = make(weight)
            assert comp.task_loss == pytest.approx(expected * factor, rel=1e-6)
            assert comp.batch_metrics["task_loss_assessed"] is True
            assert comp.batch_metrics["task_rows_used"] == 8
    # A partly zero weight still measures the rows that were weighted.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _loss, _total, comp = make(torch.tensor([1.0, 0.0] * 4))
    assert comp.batch_metrics["task_rows_used"] == 4
    assert math.isfinite(comp.task_loss)


@pytest.mark.parametrize("make", [_cfl, _ifl], ids=["counterfactual", "individual"])
def test_reduction_none_is_supported(make):
    """Measured before the fix: RuntimeError 'a Tensor with 8 elements cannot be
    converted to Scalar' from .item()."""
    y_pred, y_true, _s = _batch()
    bce = torch.nn.functional.binary_cross_entropy(y_pred, y_true.float(), reduction="none")
    _loss, total, comp = make(None, reduction="none")
    assert tuple(total.shape) == (8,)  # the returned tensor keeps one value per row
    assert comp.task_loss == pytest.approx(float(bce.mean()), rel=1e-6)
    assert comp.batch_metrics["reduction"] == "none"
    assert comp.batch_metrics["task_loss_assessed"] is True
    _l, _t, summed = make(None, reduction="sum")
    assert summed.task_loss == pytest.approx(float(bce.sum()), rel=1e-6)


# ================================================================= adversary


@pytest.mark.parametrize("bad", [2.5, 3.0001, np.float64(2.5), float("nan")])
def test_a_fractional_group_count_is_refused(bad):
    """Measured before the fix: Adversary(n_groups=2.5) built a two-group
    adversary in silence (int() truncates)."""
    from vfairness.in_processing.loss_functions.adversarial import Adversary

    with pytest.raises(ValueError, match="n_groups"):
        Adversary(input_dim=1, hidden_dims=[4], n_groups=bad)


@pytest.mark.parametrize("good, expected", [(2, 2), (3.0, 3), (np.int64(4), 4)])
def test_a_whole_group_count_still_builds(good, expected):
    """CONTROL."""
    from vfairness.in_processing.loss_functions.adversarial import Adversary

    assert Adversary(input_dim=1, hidden_dims=[4], n_groups=good).n_groups == expected
