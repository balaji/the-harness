from __future__ import annotations

import http.client
import ipaddress
import math
import socket
import ssl
import time
import urllib.parse
import zlib
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass

DEFAULT_USER_AGENT = "the-harness/0.1"
DEFAULT_HTTP_TIMEOUT_SECONDS = 20.0
MAX_HTTP_TIMEOUT_SECONDS = 60.0
MAX_RESPONSE_BYTES = 1_000_000
MAX_REDIRECTS = 5
READ_CHUNK_BYTES = 65_536

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (".localhost", ".local", ".internal")
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {"authorization", "x-api-key", "x-subscription-token", "cookie"}
)


class WebRequestError(Exception):
    """Base error raised when an HTTP fetch fails."""


class WebBlockedError(WebRequestError):
    """Raised when a URL fails scheme, credential, or SSRF safety checks."""


class WebTimeoutError(WebRequestError):
    """Raised when an HTTP request exceeds its configured deadline."""


@dataclass(frozen=True)
class ValidatedTarget:
    """Validated HTTP(S) target pinned to a resolved IP address."""

    url: str
    scheme: str
    hostname: str
    port: int
    pinned_ip: str
    host_header: str
    request_target: str


@dataclass(frozen=True)
class RawHTTPResponse:
    """Raw single-hop HTTP response returned by a transport."""

    status: int
    reason: str
    headers: dict[str, str]
    body: bytes
    body_truncated: bool = False


@dataclass(frozen=True)
class HTTPResponseData:
    """Completed HTTP response after following validated redirects."""

    url: str
    original_url: str
    status: int
    reason: str
    content_type: str
    charset: str
    body: bytes
    body_truncated: bool
    headers: dict[str, str]


Resolver = Callable[[str, int], list[str]]
Transport = Callable[
    [ValidatedTarget, str, dict[str, str], bytes | None, float, int], RawHTTPResponse
]


def is_blocked_ip(ip_str: str) -> bool:
    """Return ``True`` if ``ip_str`` is non-public, loopback, link-local, or invalid."""
    try:
        ip = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return True
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and is_blocked_ip(str(ip.ipv4_mapped)):
            return True
        if ip.sixtofour is not None and is_blocked_ip(str(ip.sixtofour)):
            return True
        if ip.teredo is not None:
            server_ip, client_ip = ip.teredo
            if is_blocked_ip(str(server_ip)) or is_blocked_ip(str(client_ip)):
                return True
    return False


def validate_url(
    url: str,
    *,
    allow_private: bool = False,
    resolver: Resolver | None = None,
) -> ValidatedTarget:
    """Validate URL scheme, credentials, host, and resolved IP addresses."""
    cleaned = url.strip()
    if not cleaned:
        raise WebBlockedError("URL must not be empty")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise WebBlockedError(
            f"Unsupported URL scheme {scheme or '(none)'!r}; only http and https are allowed"
        )
    if parsed.username is not None or parsed.password is not None:
        raise WebBlockedError("URLs containing embedded credentials are not allowed")
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise WebBlockedError("URL must include a hostname")
    port = _extract_port(parsed, scheme)
    if not allow_private and _is_blocked_hostname(hostname):
        raise WebBlockedError(f"Blocked access to local/internal hostname '{hostname}'")
    ips = _resolve_host_ips(hostname, port, resolver)
    if not allow_private:
        for ip_str in ips:
            if is_blocked_ip(ip_str):
                raise WebBlockedError(
                    f"Blocked access to private or non-public IP address ({ip_str}) for '{hostname}'"
                )
    return ValidatedTarget(
        url=cleaned,
        scheme=scheme,
        hostname=hostname,
        port=port,
        pinned_ip=ips[0],
        host_header=_format_host_header(hostname, scheme, port),
        request_target=_format_request_target(parsed),
    )


def fetch_url(  # noqa: PLR0913
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    max_bytes: int = MAX_RESPONSE_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    allow_private: bool = False,
    sensitive_headers: Collection[str] | None = None,
    resolver: Resolver | None = None,
    transport: Transport | None = None,
) -> HTTPResponseData:
    """Fetch ``url`` safely with pinned DNS IPs, redirect validation, and byte caps."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    deadline = time.monotonic() + timeout
    current_url = url.strip()
    current_method = method.upper()
    current_body = body
    req_headers = _prepare_headers(headers)
    strip_headers = _SENSITIVE_HEADERS | frozenset(h.lower() for h in sensitive_headers or ())
    prev_origin: tuple[str, str, int] | None = None
    active_transport = transport or _pinned_http_transport

    for hop in range(max_redirects + 1):
        target = validate_url(current_url, allow_private=allow_private, resolver=resolver)
        origin = (target.scheme, target.hostname, target.port)
        if prev_origin is not None and origin != prev_origin:
            req_headers = _strip_sensitive_headers(req_headers, strip_headers)
        prev_origin = origin
        remaining = _remaining_timeout(deadline)
        raw = active_transport(
            target, current_method, req_headers, current_body, remaining, max_bytes
        )
        if raw.status in _REDIRECT_STATUSES:
            location = _header_value(raw.headers, "location")
            if location:
                if hop >= max_redirects:
                    raise WebRequestError(f"Too many redirects (exceeded {max_redirects})")
                current_url = urllib.parse.urljoin(target.url, location)
                if raw.status in {301, 302, 303} and current_method != "HEAD":
                    current_method = "GET"
                    current_body = None
                    req_headers = _drop_header(req_headers, "content-type")
                continue
        content_type, charset = _parse_content_type(_header_value(raw.headers, "content-type"))
        return HTTPResponseData(
            url=target.url,
            original_url=url.strip(),
            status=raw.status,
            reason=raw.reason,
            content_type=content_type,
            charset=charset,
            body=raw.body,
            body_truncated=raw.body_truncated,
            headers=dict(raw.headers),
        )
    raise WebRequestError(f"Too many redirects (exceeded {max_redirects})")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, target: ValidatedTarget, timeout: float) -> None:
        super().__init__(target.hostname, target.port, timeout=timeout)
        self._pinned_ip = target.pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, target: ValidatedTarget, timeout: float) -> None:
        super().__init__(
            target.hostname,
            target.port,
            timeout=timeout,
            context=ssl.create_default_context(),
        )
        self._pinned_ip = target.pinned_ip
        self._sni_host = target.hostname

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self._sni_host)


def _pinned_http_transport(  # noqa: PLR0913, PLR0917
    target: ValidatedTarget,
    method: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
    max_bytes: int,
) -> RawHTTPResponse:
    deadline = time.monotonic() + timeout
    conn: http.client.HTTPConnection = (
        _PinnedHTTPSConnection(target, timeout)
        if target.scheme == "https"
        else _PinnedHTTPConnection(target, timeout)
    )
    send_headers = {**headers, "Host": target.host_header}
    if body is not None:
        send_headers["Content-Length"] = str(len(body))
    try:
        conn.request(method, target.request_target, body=body, headers=send_headers)
        response = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in response.getheaders()}
        encoding = resp_headers.get("content-encoding", "").strip().lower()
        data, truncated = _read_bounded_body(
            response, max_bytes, encoding, deadline, sock=conn.sock
        )
        return RawHTTPResponse(
            status=response.status,
            reason=response.reason,
            headers=resp_headers,
            body=data,
            body_truncated=truncated,
        )
    except TimeoutError as exc:
        raise WebTimeoutError(str(exc) or "request timed out") from exc
    except (OSError, http.client.HTTPException, ssl.SSLError, zlib.error) as exc:
        raise WebRequestError(str(exc)) from exc
    finally:
        conn.close()


def _read_bounded_body(
    response: http.client.HTTPResponse,
    max_bytes: int,
    content_encoding: str,
    deadline: float,
    *,
    sock: socket.socket | None = None,
) -> tuple[bytes, bool]:
    buf = bytearray()
    truncated = False
    decompressor = _make_decompressor(content_encoding)
    while True:
        remaining_time = _remaining_timeout(deadline)
        if sock is not None:
            sock.settimeout(remaining_time)
        chunk = response.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        remaining = max_bytes - len(buf)
        if decompressor is not None:
            piece, decompressor = _decompress_chunk(
                decompressor, chunk, content_encoding, remaining + 1
            )
        else:
            piece = chunk
        if len(piece) > remaining:
            buf.extend(piece[:remaining])
            truncated = True
            break
        buf.extend(piece)
        if decompressor is not None and decompressor.unconsumed_tail:
            truncated = True
            break
    if not truncated and decompressor is not None:
        tail = decompressor.flush()
        if len(buf) + len(tail) > max_bytes:
            buf.extend(tail[: max_bytes - len(buf)])
            truncated = True
        else:
            buf.extend(tail)
    return bytes(buf), truncated


def _make_decompressor(encoding: str) -> zlib._Decompress | None:
    if encoding == "gzip":
        return zlib.decompressobj(16 + zlib.MAX_WBITS)
    if encoding == "deflate":
        return zlib.decompressobj()
    return None


def _decompress_chunk(
    decompressor: zlib._Decompress,
    chunk: bytes,
    encoding: str,
    max_length: int,
) -> tuple[bytes, zlib._Decompress]:
    try:
        return decompressor.decompress(chunk, max_length=max_length), decompressor
    except zlib.error:
        if encoding != "deflate":
            raise
        raw = zlib.decompressobj(-zlib.MAX_WBITS)
        return raw.decompress(chunk, max_length=max_length), raw


def _extract_port(parsed: urllib.parse.SplitResult, scheme: str) -> int:
    try:
        port = parsed.port
    except ValueError as exc:
        raise WebBlockedError(f"Invalid URL port: {exc}") from exc
    if port is not None:
        return port
    return 443 if scheme == "https" else 80


def _is_blocked_hostname(hostname: str) -> bool:
    return hostname == "localhost" or hostname.endswith(_BLOCKED_HOST_SUFFIXES)


def _resolve_host_ips(hostname: str, port: int, resolver: Resolver | None) -> list[str]:
    if resolver is not None:
        ips = resolver(hostname, port)
    else:
        try:
            infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise WebRequestError(f"DNS lookup failed for '{hostname}': {exc}") from exc
        ips = list(dict.fromkeys(str(info[4][0]) for info in infos if info[4]))
    if not ips:
        raise WebRequestError(f"DNS lookup returned no addresses for '{hostname}'")
    return ips


def _format_host_header(hostname: str, scheme: str, port: int) -> str:
    host = f"[{hostname}]" if ":" in hostname else hostname
    default_port = 443 if scheme == "https" else 80
    return host if port == default_port else f"{host}:{port}"


def _format_request_target(parsed: urllib.parse.SplitResult) -> str:
    path = parsed.path or "/"
    return f"{path}?{parsed.query}" if parsed.query else path


def _prepare_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    merged: dict[str, str] = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept-Encoding": "gzip, deflate",
    }
    if headers:
        for key, value in headers.items():
            merged = _drop_header(merged, key)
            merged[key] = value
    return merged


def _strip_sensitive_headers(
    headers: dict[str, str],
    strip_names: frozenset[str] = _SENSITIVE_HEADERS,
) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in strip_names}


def _drop_header(headers: dict[str, str], name: str) -> dict[str, str]:
    lowered = name.lower()
    return {k: v for k, v in headers.items() if k.lower() != lowered}


def _header_value(headers: Mapping[str, str], name: str) -> str:
    lowered = name.lower()
    for key, value in headers.items():
        if key.lower() == lowered:
            return value
    return ""


def _parse_content_type(raw: str) -> tuple[str, str]:
    if not raw:
        return "application/octet-stream", "utf-8"
    parts = [part.strip() for part in raw.split(";")]
    mime = parts[0].lower() or "application/octet-stream"
    charset = "utf-8"
    for param in parts[1:]:
        if "=" in param:
            key, value = param.split("=", 1)
            if key.strip().lower() == "charset":
                candidate = value.strip().strip('"').strip("'")
                if candidate:
                    charset = candidate
    return mime, charset


def _remaining_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if not math.isfinite(remaining) or remaining <= 0:
        raise WebTimeoutError("request timed out")
    return remaining
