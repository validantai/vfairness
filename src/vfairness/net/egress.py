"""Egress SSRF guard for the vfairness engine (LLM proxy, judges, sidecar).
Canonical copy of the consumer net_guard, so library-side egress (api_proxy, scorers)
is guarded identically. Zero third-party deps beyond requests. See net_guard tests."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from typing import Any, Iterable, Mapping, Optional, Union
from urllib.parse import unquote, urlparse

import requests
from requests.adapters import HTTPAdapter


class SSRFError(Exception):
    """A requested egress URL is not allowed (non-public target, bad scheme, etc.)."""


class RedirectRefusedError(SSRFError):
    """A redirect was not followed: its target was refused by the guard or could not
    be read as a URL, or following it would resend the request body to another
    origin (a 307 or 308 that crosses scheme, host or port). The first hop WAS sent."""


class ResponseTooLargeError(requests.exceptions.RequestException):
    """A response body exceeded the guard's size cap and was not read further."""


#: The response-body cap a guarded request applies unless told otherwise. Every
#: caller in this package reads a JSON reply of at most a few hundred kilobytes
#: (an LLM completion, a judge verdict, a batch of model predictions), so ten
#: mebibytes leaves ample room while a hostile or broken endpoint can no longer
#: make the engine hold an unbounded body in memory.
DEFAULT_MAX_RESPONSE_BYTES = 10 * 1024 * 1024

_IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]

# Cloud-metadata endpoints are already caught by is_global (link-local / ULA), but we
# name them explicitly as belt-and-suspenders in case a future is_global change regresses.
# They are compared as ADDRESSES, never as strings: a string compare let the scoped
# spelling "fd00:ec2::254%eth0" walk past this set under allow_private (P2-23).
_EXPLICIT_BLOCK = frozenset(
    {ipaddress.ip_address("169.254.169.254"), ipaddress.ip_address("fd00:ec2::254")}
)

# The headers a caller's credential travels in. They are dropped whenever a redirect
# leaves the origin the caller named; GuardedSession(secret_headers=...) adds more.
_CREDENTIAL_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "ocp-apim-subscription-key",
        "cookie",
    }
)

# The legacy numeric host spellings inet_aton accepts: one to four parts, each
# decimal, octal (leading 0) or hex (0x). urlparse hands them through as a
# "hostname", and a resolver turns 2130706433 or 0x7f.1 into 127.0.0.1.
_LEGACY_V4 = re.compile(r"(?:0x[0-9a-f]*|[0-9]+)(?:\.(?:0x[0-9a-f]*|[0-9]+)){0,3}", re.IGNORECASE)


def _legacy_v4(text: str) -> Optional[ipaddress.IPv4Address]:
    """The address a legacy numeric spelling names, or None when it names none.

    Parsed here rather than by socket.inet_aton, whose answer differs by
    platform: on one libc "99999999999" is refused, on another it wraps to
    72.118.231.255. An overflowing part is refused, so no spelling can mean one
    address to this check and another to the resolver that dials it.
    """
    if not _LEGACY_V4.fullmatch(text):
        return None
    parts = []
    for part in text.split("."):
        low = part.lower()
        try:
            if low.startswith("0x"):
                parts.append(int(low[2:] or "0", 16))
            elif len(low) > 1 and low.startswith("0"):
                parts.append(int(low, 8))
            else:
                parts.append(int(low, 10))
        except ValueError:
            return None
    # The last part fills every byte the earlier parts left (inet_aton's rule).
    widths = {1: (32,), 2: (8, 24), 3: (8, 8, 16), 4: (8, 8, 8, 8)}[len(parts)]
    value = 0
    for number, bits in zip(parts, widths):
        if number >= (1 << bits):
            return None
        value = (value << bits) | number
    return ipaddress.IPv4Address(value)


def _parse_ip(text: str) -> Optional[tuple[_IPAddress, Optional[str]]]:
    """``(address, zone)`` for an IP literal in any spelling, or None if it is not one.

    Accepts the bracketed URL form, a percent-encoded zone id ("%25eth0", RFC
    6874) or a bare one ("%eth0"), and the legacy numeric IPv4 forms. The zone is
    stripped and returned on its own, so every decision below is taken on the
    address alone.
    """
    raw = unquote(str(text)).strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    zone: Optional[str] = None
    if "%" in raw:
        raw, zone = raw.split("%", 1)
    try:
        addr: Optional[_IPAddress] = ipaddress.ip_address(raw)
    except ValueError:
        addr = None if zone is not None else _legacy_v4(raw)
    if addr is None:
        return None
    if zone is not None and isinstance(addr, ipaddress.IPv4Address):
        return None  # IPv4 has no zones; this is not an address
    return addr, zone


# RV-02 (5 Nov 2026): the private ranges an OPERATOR may unlock with allow_private,
# for a model server on the operator's own network (the local judges of the LLM
# lane run on a LAN host, not on the machine that runs the engine). RFC 1918 and
# IPv6 unique-local only. Link-local (169.254.0.0/16, fe80::/10, which holds the
# cloud-metadata address), shared CGNAT space and every other non-global range
# stay refused whatever is asked for.
_OPERATOR_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)


def _ip_is_forbidden(
    ip_str: str, allow_loopback: bool = False, allow_private: bool = False
) -> bool:
    """True if this IP must never be an egress target.

    Uses ipaddress.is_global as the primary rule, PLUS explicit refusals for the
    three families this docstring used to credit is_global with and it does not
    cover. is_global is False for private (RFC1918), loopback, link-local (incl.
    169.254.169.254), unique-local (fc00::/7), CGNAT, documentation and other
    non-routable ranges. IPv4-mapped IPv6 is unwrapped first so ::ffff:127.0.0.1
    cannot smuggle a loopback past the check.

    MULTICAST, RESERVED AND UNSPECIFIED ARE NOT COVERED BY is_global AND ARE
    REFUSED HERE (2026-09-30). The claim above read "reserved, unspecified,
    multicast" for years and only ``unspecified`` is true of CPython's IPv4
    table; the v6 table covers none of the three. Measured on this module with
    the default (most restrictive) settings, every one of these returned
    ALLOWED from ``validate_endpoint``, ``GuardedSession.get_adapter`` and
    therefore ``guarded_post``:

        224.0.0.1        all-hosts multicast      is_global True
        224.0.0.251      mDNS multicast           is_global True
        239.255.255.250  SSDP multicast           is_global True
        ff02::1          v6 all-nodes multicast   is_global True
        ff05::1:3        v6 site-local multicast  is_global True
        64:ff9b::7f00:1  NAT64 well-known prefix embedding 127.0.0.1
        64:ff9b::a9fe:a9fe   the same prefix embedding 169.254.169.254
        ::a00:1          deprecated IPv4-compatible form of 10.0.0.1

    The last three are the door ``ipv4_mapped`` was unwrapped to close, spelled
    two other ways: an embedded loopback / RFC1918 / cloud-metadata address that
    reaches the same internal service on any host with NAT64 or v4-compatible
    addressing configured. They are all inside ``is_reserved``
    (64:ff9b::/96 and ::/96), so the reserved clause closes them without a
    per-prefix unwrap table that could go stale.

    ORDER MATTERS AND IS NOT ARBITRARY. ``::1`` is BOTH is_loopback and
    is_reserved, so a reserved refusal placed above the loopback carve-out
    would refuse an operator's own ``https://[::1]:8080`` model server and
    break the first-class local-endpoint case. The loopback decision is
    therefore taken first, below _EXPLICIT_BLOCK and above the three new
    refusals.

    allow_loopback carves out LOOPBACK ONLY (127.0.0.0/8, ::1) for the
    first-class case of an operator pointing the engine at a model server on
    their own machine (Ollama, vLLM, a test stub). It is opt-in per call and
    never widens to RFC1918, link-local or cloud-metadata: _EXPLICIT_BLOCK is
    enforced above it, so 169.254.169.254 stays refused whatever the caller
    asks for.

    allow_private carves out RFC 1918 (10/8, 172.16/12, 192.168/16) and IPv6
    unique-local (fc00::/7) ONLY, for a model server on the operator's own
    network (RV-02, 5 Nov 2026: the LLM lane's local judges run on a LAN host).
    It is for an endpoint the OPERATOR configured, never for a URL that arrived
    in a task payload: a caller-supplied URL keeps the default. It never widens
    to link-local, CGNAT, multicast, reserved or the cloud-metadata addresses,
    and it does not imply allow_loopback. Deprecated IPv6 site-local
    (fec0::/10) is refused under every posture although is_global calls it
    global.

    THE ZONE ID IS STRIPPED BEFORE ANY DECISION (P2-23, 2026-11-29). The
    explicit block used to be a set of STRINGS checked against ``str(addr)``,
    and ``str(IPv6Address("fd00:ec2::254%eth0"))`` keeps the "%eth0". The
    fc00::/7 membership test ignores the zone, so with allow_private=True the
    AWS IPv6 metadata address passed when spelled with any zone id. Every
    spelling is now parsed to an address (zone removed, legacy numeric IPv4
    forms read) and the metadata addresses are matched as addresses. The
    6to4, NAT64 and v4-compatible embeddings of them are refused by the
    non-global and reserved rules below, which no opt-in widens.
    """
    parsed = _parse_ip(ip_str)
    if parsed is None:
        return True  # not parseable -> refuse
    addr: _IPAddress = parsed[0]
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr in _EXPLICIT_BLOCK:
        return True
    # Loopback is the ONLY range an explicit opt-in can unlock, and it is decided
    # first because ::1 also matches is_reserved below.
    if addr.is_loopback:
        return not allow_loopback
    if addr.is_multicast or addr.is_reserved or addr.is_unspecified:
        return True
    # DEPRECATED IPv6 SITE-LOCAL, fec0::/10 (leftovers wave, 2026-11-30).
    # is_global is True for it (RFC 3879 asks new code to read the prefix as
    # global unicast), so fec0::1 passed under every posture. No registry ever
    # allocated it, so no public endpoint lives there, while legacy networks
    # still use it internally: refused, and no opt-in unlocks it.
    if isinstance(addr, ipaddress.IPv6Address) and addr.is_site_local:
        return True
    if allow_private and any(addr in net for net in _OPERATOR_PRIVATE_NETWORKS):
        return False
    return not addr.is_global


def _resolve_ips(host: str, port: int) -> list[str]:
    """Resolve host to every A/AAAA address (deduped). Raise SSRFError on failure."""
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise SSRFError(f"cannot resolve host '{host}': {exc}") from exc
    except UnicodeError as exc:
        # The IDNA codec refuses a label over 63 characters or an empty one
        # before any lookup. It escaped as a bare UnicodeError (R-06 audit,
        # 2026-11-30), which a caller catching SSRFError did not catch.
        raise SSRFError(f"host '{host}' is not a valid hostname: {exc}") from exc
    # sockaddr is (host, port) for AF_INET and (host, port, flow, scope) for AF_INET6,
    # so typeshed types element 0 as str | int; the address is always the str.
    ips = sorted({str(info[4][0]) for info in infos})
    if not ips:
        raise SSRFError(f"host '{host}' did not resolve to any address")
    return ips


def validate_endpoint(
    url: str, allow_http: bool = False, allow_loopback: bool = False, allow_private: bool = False
) -> tuple[str, int, list[str]]:
    """Validate an egress URL. Return (host, port, vetted_ips) or raise SSRFError.

    Refuses: a non-http(s) scheme; http unless allow_http; a missing host; a host
    that does not resolve; and any host whose resolved set contains a non-public IP
    (all-or-nothing, so a mixed public/private result is refused, not partially used).

    allow_loopback additionally permits 127.0.0.0/8 and ::1 (a local model server or
    test stub). It does NOT permit any other private range and never permits the
    cloud-metadata addresses. Default False: an untrusted, user-supplied URL must be
    validated with the default, and only a deliberate local-endpoint call opts in.

    allow_private additionally permits RFC 1918 and IPv6 unique-local addresses (an
    operator's model server on its own network; see _ip_is_forbidden). Default False,
    and only for an endpoint the operator configured, never one from a task payload.

    Every host is parsed as an address first, in any spelling (an IPv6 zone id,
    percent-encoded or not, is stripped and the address alone is judged; the
    legacy numeric IPv4 forms such as 2130706433 or 0x7f.1 are read as the
    address they name), so ``vetted_ips`` always holds plain addresses. A
    malformed URL, an out-of-range port, port 0 and a hostname the IDNA codec
    refuses (a label over 63 characters, an empty label) raise SSRFError, never
    a bare ValueError or UnicodeError.
    """
    try:
        parsed = urlparse((url or "").strip())
        explicit_port = parsed.port
    except ValueError as exc:
        # urlparse raises ValueError for an unclosed IPv6 bracket and .port for a
        # port outside 0..65535 or one that is not a number. A caller that
        # catches SSRFError to report "nothing was dialled" must see this too.
        raise SSRFError(f"URL is malformed: {exc}") from exc
    scheme = (parsed.scheme or "").lower()
    if scheme == "https" or (allow_http and scheme == "http"):
        pass
    else:
        raise SSRFError(f"scheme '{scheme or '(none)'}' not allowed (https required)")
    host = parsed.hostname
    if not host:
        raise SSRFError("URL has no host")
    if explicit_port == 0:
        raise SSRFError("port 0 is not a port a request can be sent to")
    port = explicit_port or (443 if scheme == "https" else 80)

    # A bare IP literal is validated directly; a hostname is resolved and every
    # returned address is checked.
    literal = _parse_ip(host)
    if literal is None and "%" in host:
        # A zone id is only meaningful on an IPv6 literal; anything else carrying
        # one is neither an address nor a hostname.
        raise SSRFError(f"host '{host}' is not a valid address or hostname")
    if literal is None and _LEGACY_V4.fullmatch(host):
        # Numeric but no valid address (a part overflows): never hand it to a
        # resolver, which may wrap it to an address this check never judged.
        raise SSRFError(f"numeric host '{host}' is not a valid IPv4 address")
    ips = [str(literal[0])] if literal is not None else _resolve_ips(host, port)

    for ip in ips:
        if _ip_is_forbidden(ip, allow_loopback=allow_loopback, allow_private=allow_private):
            raise SSRFError(f"endpoint '{host}' resolves to a non-public address ({ip}); refused")
    # A resolver can return a scoped address ("fe80::1%en0"); what is dialled is
    # the address the check judged, never a spelling it did not.
    plain = []
    for ip in ips:
        parsed_ip = _parse_ip(ip)
        assert parsed_ip is not None  # _ip_is_forbidden refused every unparseable one
        plain.append(str(parsed_ip[0]))
    return host, port, plain


def _host_header(host: str, port: Optional[int]) -> str:
    """The Host header for a URL host: an IPv6 literal is bracketed (RFC 7230 5.4)."""
    value = f"[{host}]" if ":" in host else host
    return value if port is None else f"{value}:{port}"


def _origin(url: str, *, strict: bool = False) -> tuple[str, str, int]:
    """(scheme, host, port) with the scheme's default port filled in.

    ``strict`` raises ValueError for a port that cannot be read instead of
    filling in the default: a credential decision must not read
    'a.example:99999' as 'a.example:80'.
    """
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    try:
        port = parsed.port
    except ValueError:
        if strict:
            raise
        port = None
    return scheme, (parsed.hostname or ""), port or (443 if scheme == "https" else 80)


def _check_cap(cap: object) -> int:
    """A response cap must be a positive whole number of bytes."""
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError(
            f"max_response_bytes must be a positive whole number of bytes, not {cap!r}"
        )
    return cap


def _read_capped(response: requests.Response, cap: int) -> None:
    """Read a response body into memory, refusing it once it passes ``cap`` bytes.

    Read in chunks, so an oversized body is abandoned after at most one chunk
    past the cap instead of being held whole. The cap applies to the DECODED
    body, so a small compressed reply that expands past it is refused too.
    """
    if response.raw is None:
        return  # nothing on the wire to read (a stubbed or already-built response)
    declared = (response.headers.get("Content-Length") or "").strip()
    if declared.isdigit() and int(declared) > cap:
        response.close()
        raise ResponseTooLargeError(
            f"the response declares {int(declared)} bytes, above the cap of {cap} bytes; "
            "it was not read",
            response=response,
        )
    chunks = []
    total = 0
    for chunk in response.iter_content(64 * 1024):
        total += len(chunk)
        if total > cap:
            response.close()
            raise ResponseTooLargeError(
                f"the response body passed the cap of {cap} bytes and was not read further",
                response=response,
            )
        chunks.append(chunk)
    response._content = b"".join(chunks)
    response._content_consumed = True


def _refuse_unasked_proxy(proxies: Optional[Mapping[Any, Any]], allow_proxy: bool) -> None:
    """Raise SSRFError when ``proxies`` routes anywhere and no proxy was allowed.

    A proxy decides where a request really goes, so the vetted-IP pin cannot
    vouch for a proxied request. The key is named, never the value: a proxy URL
    can carry a password.
    """
    if allow_proxy or not proxies:
        return
    routed = sorted(
        str(key) for key, value in proxies.items() if value and str(key).lower() != "no_proxy"
    )
    if routed:
        raise SSRFError(
            f"a proxy was given for {', '.join(routed)}; the guard dials the vetted address "
            "directly and routes through a proxy only with allow_proxy=True"
        )


class PinnedIPAdapter(HTTPAdapter):
    """A requests adapter that connects to a PRE-VETTED IP while keeping the original
    hostname for TLS SNI + certificate verification (so cert checks still pass) and for
    the Host header. Pinning to the already-validated IP defeats DNS rebinding: urllib3
    never re-resolves the hostname, so it cannot be pointed at a private address after
    our check.

    THE REQUEST URL IS NEVER REWRITTEN (P2-23, 2026-11-29). send() used to replace
    the caller's PreparedRequest.url with the IP in place, so requests built
    response.url and every redirect from the IP: a relative ``Location: /next``
    became ``https://<ip>/next``, the next hop was pinned with the IP as its TLS
    hostname (no real certificate verifies) and as its Host header, and a
    same-host redirect lost Authorization because the IP URL no longer matched the
    hostname. The IP is now substituted only where urllib3 picks the connection
    pool (build_connection_pool_key_attributes, and get_connection on requests
    before 2.32); the URL, the Host header and SNI keep the hostname. A request
    for any host other than the pinned one is refused rather than dialled
    unpinned.

    ``max_response_bytes`` caps every non-streamed body this adapter reads (see
    :data:`DEFAULT_MAX_RESPONSE_BYTES`); a larger one raises ResponseTooLargeError.

    A PROXY IS REFUSED UNLESS ``allow_proxy=True`` (2026-11-29). Behind a forward
    proxy a plain-http request line carries the hostname and the proxy resolves
    it itself, so a name that resolves to an internal address at the proxy was
    reachable however this adapter had vetted it. send() raises SSRFError for any
    ``proxies`` mapping that routes somewhere, before anything is dialled. With
    ``allow_proxy=True`` the IP pin does NOT hold for plain http and the proxy is
    trusted to enforce egress policy; for https the CONNECT tunnel targets the
    vetted IP and the certificate is verified against the hostname
    (proxy_manager_for), so the pin holds there.
    """

    def __init__(
        self,
        host: str,
        pinned_ip: str,
        tls: bool = True,
        *,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        allow_proxy: bool = False,
        **kwargs,
    ):
        self._pin_host = host
        self._pin_ip = pinned_ip
        self._max_response_bytes = _check_cap(max_response_bytes)
        self._allow_proxy = bool(allow_proxy)
        # tls=False for the http:// mount. server_hostname/assert_hostname are
        # HTTPSConnection-only kwargs; urllib3 does not strip them for plain-HTTP
        # pools, so setting them globally made every http:// request die with
        # "HTTPConnection.__init__() got an unexpected keyword argument
        # 'assert_hostname'". Pinning still applies without them; there is simply
        # no certificate to bind to the hostname on a cleartext connection.
        self._pin_tls = tls
        super().__init__(**kwargs)

    def _pinned(self, url: str) -> bool:
        host = urlparse(url).hostname
        if host != self._pin_host:
            raise SSRFError(
                f"adapter pinned to '{self._pin_host}' was asked to send to '{host}'; "
                "refused rather than dialled without a vetted address"
            )
        return True

    def send(self, request, **kwargs):
        self._pinned(request.url)
        # Checked here, on the mapping requests hands the adapter, so a proxy
        # from a session, from a request or from an environment a caller turned
        # trust_env back on for is refused alike.
        _refuse_unasked_proxy(kwargs.get("proxies"), self._allow_proxy)
        # A copy, so the caller's request (which requests reuses to build the next
        # redirect hop) carries neither this hop's Host header nor any rewrite.
        request = request.copy()
        request.headers["Host"] = _host_header(self._pin_host, urlparse(request.url).port)
        response = super().send(request, **kwargs)
        if not kwargs.get("stream", False):
            _read_capped(response, self._max_response_bytes)
        return response

    def build_connection_pool_key_attributes(self, request, verify, cert=None):
        # requests >= 2.32 picks the pool here: dial the vetted IP, while the
        # pool manager's server_hostname / assert_hostname keep TLS on the name.
        host_params, pool_kwargs = super().build_connection_pool_key_attributes(
            request, verify, cert
        )
        if self._pinned(request.url):
            host_params["host"] = self._pin_ip
        return host_params, pool_kwargs

    def get_connection(self, url, proxies=None):
        # requests < 2.32 picks the pool here instead, from the URL alone.
        if self._pinned(url):
            parsed = urlparse(url)
            netloc = _host_header(self._pin_ip, parsed.port)
            url = parsed._replace(netloc=netloc).geturl()
        return super().get_connection(url, proxies)

    def init_poolmanager(self, *args, **kwargs):
        # server_hostname drives SNI; assert_hostname makes urllib3 verify the peer cert
        # against the real hostname even though we dialed an IP. Both are HTTPS-only:
        # see the note in __init__ for why they must not reach a plain-HTTP pool.
        if self._pin_tls:
            kwargs["server_hostname"] = self._pin_host
            kwargs["assert_hostname"] = self._pin_host
        return super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        # Reached only with allow_proxy=True. The proxy manager is built apart
        # from init_poolmanager, so without these the tunnelled TLS session was
        # verified against the vetted IP and failed for every real certificate.
        if self._pin_tls:
            proxy_kwargs.setdefault("server_hostname", self._pin_host)
            proxy_kwargs.setdefault("assert_hostname", self._pin_host)
        return super().proxy_manager_for(proxy, **proxy_kwargs)


class GuardedSession(requests.Session):
    """A requests Session that re-runs the SSRF guard on EVERY hop, including the
    targets of HTTP redirects.

    A plain PinnedIPAdapter validates and pins exactly one host: the one
    validate_endpoint() vetted up front. requests, however, follows 3xx redirects by
    default (allow_redirects defaults to True), and a redirect Location can name a host
    the guard never saw. PinnedIPAdapter.send() only rewrites/pins when the request
    host equals its one pinned host; for any OTHER host it falls straight through to
    the network with no _ip_is_forbidden() check. That turned the guard into a one-hop
    speed bump: a single 302 to 169.254.169.254 (or any RFC1918 / loopback host)
    reached cloud metadata / internal services unchecked.

    This session closes that hole by overriding get_adapter(). requests calls
    get_adapter() for the original request AND, via
    resolve_redirects() -> send() -> get_adapter(), for every redirect hop. Each URL
    is run through validate_endpoint() (scheme, host, and EVERY resolved IP including
    IPv6/IPv4-mapped and decimal/hex/octal encodings, refusing private / loopback /
    link-local / cloud-metadata) and served by a PinnedIPAdapter pinned to that hop's
    freshly resolved IP. A hop that fails raises SSRFError, so the redirect is refused
    before any request is dialled to the forbidden target. Because resolution happens
    per hop, a DNS rebind between hops is caught as well. max_redirects is clamped so a
    redirect loop cannot spin the guard indefinitely.

    A REDIRECT THAT LEAVES THE ORIGIN CARRIES NO CREDENTIAL AND NO BODY (P2-23,
    2026-11-29). requests strips only Authorization on a host change, and only
    when the URL still names the host; a 307 from api.example to other.example
    forwarded the ``x-api-key`` header the scorers, the judge and the sidecar
    send, and the POST body with it. On any redirect that changes scheme, host or
    port, every credential header (Authorization, Proxy-Authorization, x-api-key,
    api-key, Cookie and the like, plus ``secret_headers``) is dropped, and a 307
    or 308, which would resend the body, is refused with RedirectRefusedError
    instead of followed. A same-origin redirect keeps both, as before.

    ``max_response_bytes`` caps every non-streamed response body each hop reads,
    redirect bodies included (ResponseTooLargeError above it).

    NO PROXY THE CALLER DID NOT NAME, AND NONE AT ALL WITHOUT ``allow_proxy``
    (2026-11-29). requests' default ``trust_env=True`` routed every request
    through HTTP_PROXY / HTTPS_PROXY / ALL_PROXY (or the operating system's proxy
    settings), and a plain-http request line hands the proxy the HOSTNAME, which
    the proxy resolves itself: measured on a loopback proxy stub, a name the
    guard had vetted as public was fetched from the address the proxy resolved
    it to. ``trust_env`` is now False, so the environment's proxy settings and
    NO_PROXY are never read, and neither is .netrc, whose credentials requests
    used to attach to any host listed there. REQUESTS_CA_BUNDLE and
    CURL_CA_BUNDLE are still honoured exactly as requests honours them
    (merge_environment_settings). An explicit ``proxies=`` on a request, or
    ``Session.proxies``, raises SSRFError unless ``allow_proxy=True``. With
    ``allow_proxy=True`` the IP pin does NOT hold for plain http: the proxy
    resolves the name and is trusted to enforce egress policy. For https the
    CONNECT tunnel targets the vetted IP and TLS is verified against the
    hostname, so the pin holds; a proxy that allows CONNECT only by hostname
    will refuse it.
    """

    # Bound redirect chains: every hop is validated, but a chain must not spin.
    _GUARD_MAX_REDIRECTS = 5

    def __init__(
        self,
        *,
        allow_http: bool = False,
        allow_loopback: bool = False,
        allow_private: bool = False,
        max_retries=None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        secret_headers: Iterable[str] = (),
        allow_proxy: bool = False,
    ) -> None:
        super().__init__()
        # The guard dials what it vetted; the environment does not get to put a
        # proxy, or a .netrc credential, in between (see the class docstring).
        self.trust_env = False
        self._guard_allow_proxy = bool(allow_proxy)
        self._guard_allow_http = allow_http
        self._guard_allow_loopback = allow_loopback
        self._guard_allow_private = allow_private
        self._guard_max_retries = max_retries
        self._guard_max_response_bytes = _check_cap(max_response_bytes)
        if isinstance(secret_headers, str):
            raise TypeError("secret_headers takes a sequence of header names, not one string")
        self._guard_secret_headers = _CREDENTIAL_HEADERS | {
            str(name).strip().lower() for name in secret_headers
        }
        self.max_redirects = self._GUARD_MAX_REDIRECTS
        # Cache the pinned adapter per (scheme, host, port): the primary host is
        # validated once and reused (the pin already defeats same-host rebinding),
        # while each distinct redirect host is validated the first time it is seen.
        self._guard_adapters: dict[tuple[str, str, int], PinnedIPAdapter] = {}

    def merge_environment_settings(self, url, proxies, stream, verify, cert):
        # trust_env=False also switched off requests' CA bundle variables. They
        # name which certificates to trust, not where to connect, so they are
        # read here by requests' own rule: only when verify is True or unset.
        if verify is True or verify is None:
            verify = (
                os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE") or verify
            )
        return super().merge_environment_settings(url, proxies, stream, verify, cert)

    def rebuild_auth(self, prepared_request, response) -> None:
        # Scheme, host AND port decide the origin, so http to https on one host,
        # or one host on another port, drops every credential (requests itself
        # keeps Authorization on an http to https upgrade). A Location whose
        # origin cannot even be read counts as another origin, and the drop runs
        # in a finally: requests' own rule raises ValueError on a bad port or
        # bracket, and no credential may stay on a request the guard never vetted.
        try:
            same_origin = _origin(response.request.url, strict=True) == _origin(
                prepared_request.url, strict=True
            )
        except ValueError:
            same_origin = False
        try:
            super().rebuild_auth(prepared_request, response)
        finally:
            if not same_origin:
                self._drop_credentials(prepared_request)

    def _drop_credentials(self, prepared_request) -> None:
        for name in list(prepared_request.headers):
            if name.lower() in self._guard_secret_headers:
                del prepared_request.headers[name]

    def rebuild_method(self, prepared_request, response) -> None:
        super().rebuild_method(prepared_request, response)
        if (
            response.status_code in (307, 308)
            and prepared_request.body is not None
            and _origin(response.request.url) != _origin(prepared_request.url)
        ):
            src, dst = _origin(response.request.url), _origin(prepared_request.url)
            raise RedirectRefusedError(
                f"a {response.status_code} redirect from {src[0]}://{src[1]}:{src[2]} to "
                f"{dst[0]}://{dst[1]}:{dst[2]} was not followed: it would resend the request "
                "body to an origin the caller did not name"
            )

    def resolve_redirects(self, resp, req, *args, **kwargs):
        # A refusal on a redirect hop comes AFTER the first hop was sent, with its
        # credentials, to the origin the caller named; only the redirect target got
        # nothing. Raised as RedirectRefusedError so a caller can say which of the
        # two happened instead of claiming nothing left the process (2026-11-29).
        # The refusal names the response whose Location was refused. It named the
        # first origin, so on a chain a.example -> b.example -> metadata it said
        # a.example's redirect was not followed, when it was and b.example's was not.
        last = resp
        try:
            for item in super().resolve_redirects(resp, req, *args, **kwargs):
                if isinstance(item, requests.Response):
                    last = item
                yield item
        except RedirectRefusedError:
            raise
        except (SSRFError, ValueError, requests.exceptions.URLRequired) as exc:
            # Every failure to parse or vet the next target is a refusal of that
            # redirect. UnicodeError (an IDNA-invalid hostname, R-06) is a
            # ValueError, and so is what urlparse and requests raise for a Location
            # they cannot read: 'http://[::1' gave ValueError('Invalid IPv6 URL'),
            # a port of 99999 or 'abc' and a bracketed non-address the same, and
            # requests' InvalidURL / InvalidSchema / MissingSchema subclass it too.
            # Raised bare, they passed every caller that catches SSRFError (G2-11,
            # 2026-12-01). Network failures on a vetted hop (ConnectionError,
            # Timeout) are not ValueErrors and keep their own type.
            src = _origin(last.url or req.url)  # a URL that was vetted and sent
            raise RedirectRefusedError(
                f"a redirect from {src[0]}://{src[1]}:{src[2]} was not followed: {exc}"
            ) from exc

    def get_adapter(self, url: str) -> PinnedIPAdapter:
        try:
            parsed = urlparse(url)
            explicit_port = parsed.port
        except ValueError as exc:
            raise SSRFError(f"URL is malformed: {exc}") from exc
        scheme = (parsed.scheme or "").lower()
        host = parsed.hostname or ""
        port = explicit_port or (443 if scheme == "https" else 80)
        key = (scheme, host, port)
        cached = self._guard_adapters.get(key)
        if cached is not None:
            return cached
        # Validate this exact target. This is what makes a redirect to a private /
        # loopback / link-local / cloud-metadata host fail closed: resolve_redirects()
        # routes every hop back through here, so validate_endpoint() sees it too.
        vetted_host, _port, ips = validate_endpoint(
            url,
            allow_http=self._guard_allow_http,
            allow_loopback=self._guard_allow_loopback,
            allow_private=self._guard_allow_private,
        )
        adapter_kwargs = {}
        if self._guard_max_retries is not None:
            adapter_kwargs["max_retries"] = self._guard_max_retries
        adapter = PinnedIPAdapter(
            vetted_host,
            ips[0],
            tls=(scheme == "https"),
            max_response_bytes=self._guard_max_response_bytes,
            allow_proxy=self._guard_allow_proxy,
            **adapter_kwargs,
        )
        self._guard_adapters[key] = adapter
        return adapter

    def close(self) -> None:
        """Close every pinned adapter, then the parent session.

        ONE FAILING close() USED TO STRAND EVERYTHING AFTER IT (2026-09-27). The
        loop had no try/finally, so the first adapter whose ``close()`` raised
        aborted it. Measured on a session holding a raising adapter and one healthy
        one, with a recording adapter mounted on the parent session:

            before: RuntimeError('poolmanager gone') propagated,
                    len(self._guard_adapters) == 2 (nothing cleared),
                    the parent session's adapter was NOT closed (super().close()
                    never reached), so its connection pools leaked
            after:  the same RuntimeError propagates,
                    len(self._guard_adapters) == 0,
                    the parent session's adapter IS closed

        The exception still reaches the caller: a failing close is a real failure
        and swallowing it would be the other defect. What it may not do is decide
        that the remaining sockets stay open. ``HTTPAdapter.close()`` is
        ``poolmanager.clear()`` and does not normally raise, so this is hardening,
        not a live failure.
        """
        failures: list[BaseException] = []
        for adapter in self._guard_adapters.values():
            try:
                adapter.close()
            except Exception as exc:
                failures.append(exc)
        self._guard_adapters.clear()
        try:
            super().close()
        except Exception as exc:
            failures.append(exc)
        if failures:
            first = failures[0]
            if len(failures) > 1:
                first.add_note(
                    f"GuardedSession.close: {len(failures)} close() calls failed. The "
                    f"others were {[repr(exc) for exc in failures[1:]]}. Every adapter "
                    "and the parent session were still closed before this was raised."
                )
            raise first


def guarded_post(
    url: str,
    *,
    allow_http: bool = False,
    allow_loopback: bool = False,
    allow_private: bool = False,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    secret_headers: Iterable[str] = (),
    allow_proxy: bool = False,
    **kwargs,
) -> requests.Response:
    """A drop-in for requests.post that first validates the URL (SSRF guard) and pins
    the connection to the vetted IP. Raises SSRFError if the URL is not allowed; other
    kwargs (json, headers, timeout, ...) pass straight through to requests.

    The body is read in chunks and refused with ResponseTooLargeError once it passes
    ``max_response_bytes`` (default :data:`DEFAULT_MAX_RESPONSE_BYTES`). ``stream=True``
    is refused: the session closes before this returns, so a streamed body could not
    be read anyway. A redirect to another origin drops every credential header
    (``secret_headers`` names any extra one) and a cross-origin 307/308 is refused
    with RedirectRefusedError; see GuardedSession.

    Redirects are guarded too: the request runs on a GuardedSession, which re-runs
    validate_endpoint() on every redirect hop and refuses a 3xx Location that points
    at a private / loopback / link-local / cloud-metadata host. Validating only the
    original URL (the requests default) let a single 302 defeat the whole guard.

    allow_private (RV-02) is passed to every hop's check, so an operator's LAN model
    server is reachable while a redirect from it to link-local or cloud metadata is
    still refused.

    No proxy from the environment is used (HTTP_PROXY, HTTPS_PROXY, ALL_PROXY and
    .netrc are ignored; REQUESTS_CA_BUNDLE and CURL_CA_BUNDLE are honoured). A
    ``proxies=`` argument raises SSRFError unless ``allow_proxy=True``; with it, the
    IP pin does not hold for plain http, because the proxy resolves the hostname
    itself, and the proxy is trusted to enforce egress policy. See GuardedSession."""
    if kwargs.pop("stream", False):
        raise ValueError(
            "guarded_post reads the whole body under its size cap and closes the session "
            "before it returns, so stream=True cannot be honoured"
        )
    # Eager check on the initial URL so a forbidden or malformed target raises a clear
    # SSRFError before any request is prepared; GuardedSession re-checks each hop after.
    validate_endpoint(
        url, allow_http=allow_http, allow_loopback=allow_loopback, allow_private=allow_private
    )
    session = GuardedSession(
        allow_http=allow_http,
        allow_loopback=allow_loopback,
        allow_private=allow_private,
        max_response_bytes=max_response_bytes,
        secret_headers=secret_headers,
        allow_proxy=allow_proxy,
    )
    try:
        return session.post(url, **kwargs)
    finally:
        session.close()
