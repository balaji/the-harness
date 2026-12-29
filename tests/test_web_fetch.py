from __future__ import annotations

import asyncio
import gzip
import http.server
import io
import json
import re
import threading
import time
from typing import TYPE_CHECKING

import pytest

from the_harness.runtime.tool_execution import classify_execution_result
from the_harness.tools._html_markdown import html_to_markdown
from the_harness.tools._web_http import (
    RawHTTPResponse,
    ValidatedTarget,
    WebBlockedError,
    WebRequestError,
    WebTimeoutError,
    _read_bounded_body,
    _remaining_timeout,
    fetch_url,
    is_blocked_ip,
    validate_url,
)
from the_harness.tools.protocol import ToolContext
from the_harness.tools.web_fetch import WebFetchTool

if TYPE_CHECKING:
    from pathlib import Path


def _public_resolver(host: str, port: int) -> list[str]:
    return ["93.184.216.34"]


class TestHTMLToMarkdown:
    def test_converts_core_elements_and_strips_non_content(self) -> None:
        html = """
        <!doctype html>
        <html>
          <head>
            <title>Sample   Docs</title>
            <style>body { color: red; }</style>
            <script>alert("xss")</script>
          </head>
          <body>
            <noscript>Enable JS</noscript>
            <svg><text>ignored svg</text></svg>
            <h1>Main Heading</h1>
            <p>Hello <strong>bold</strong> and <em>italic</em> with <code>x = 1</code>.</p>
            <p>Entities: &amp; &lt;tag&gt; &quot;quoted&quot;.</p>
            <blockquote>Quoted wisdom</blockquote>
            <pre><code class="language-python">def add(a, b):\n    return a + b</code></pre>
            <ul>
              <li>One</li>
              <li>Two
                <ol>
                  <li>Sub A</li>
                  <li>Sub B</li>
                </ol>
              </li>
            </ul>
            <p>
              <a href="/guide/start">Start guide</a>
              <a href="https://example.com/same">https://example.com/same</a>
              <a href="javascript:alert(1)">Bad link</a>
              <img src="/logo.png" alt="Logo">
              <img src="/decorative.png" alt="">
            </p>
            <table>
              <tr><th>Key</th><th>Value</th></tr>
              <tr><td>Port</td><td>8080</td></tr>
            </table>
          </body>
        </html>
        """
        result = html_to_markdown(html, base_url="https://example.com/docs/index.html")
        assert result.title == "Sample Docs"
        md = result.markdown
        assert "# Main Heading" in md
        assert "Hello **bold** and *italic* with `x = 1`." in md
        assert 'Entities: & <tag> "quoted".' in md
        assert "> Quoted wisdom" in md
        assert "```python\ndef add(a, b):\n    return a + b\n```" in md
        assert "- One" in md
        assert "- Two" in md
        assert "  1. Sub A" in md
        assert "  2. Sub B" in md
        assert "[Start guide](https://example.com/guide/start)" in md
        assert "https://example.com/same" in md
        assert "[https://example.com/same](https://example.com/same)" not in md
        assert "javascript:" not in md
        assert "Bad link" in md
        assert "![Logo](https://example.com/logo.png)" in md
        assert "decorative.png" not in md
        assert "| Key | Value |" in md
        assert "| --- | --- |" in md
        assert "| Port | 8080 |" in md
        for forbidden in ("alert", "color: red", "Enable JS", "ignored svg"):
            assert forbidden not in md

    def test_skips_svg_title_in_head_and_preserves_table_links(self) -> None:
        html = """
        <html>
          <head>
            <svg><title>Icon Title</title></svg>
            <title>Real Page Title</title>
          </head>
          <body>
            <table>
              <tr><th>Resource</th><th>URL</th></tr>
              <tr>
                <td><a href="/docs/guide">Guide</a></td>
                <td><a href="https://example.com/raw">https://example.com/raw</a></td>
              </tr>
            </table>
          </body>
        </html>
        """
        result = html_to_markdown(html, base_url="https://example.com")
        assert result.title == "Real Page Title"
        assert "| [Guide](https://example.com/docs/guide) | https://example.com/raw |" in (
            result.markdown
        )


class TestSSRFAndSchemeValidation:
    @pytest.mark.parametrize(
        "url",
        [
            "",
            "   ",
            "file:///etc/passwd",
            "ftp://example.com/file.txt",
            "gopher://example.com/1",
            "javascript:alert(1)",
            "data:text/html,<h1>hi</h1>",
            "example.com/no-scheme",
            "http://user:pass@example.com/",
            "https://token@example.com/",
            "http:///no-host",
            "http://localhost/secret",
            "http://sub.localhost/secret",
            "http://printer.local/",
            "http://metadata.google.internal/computeMetadata/v1/",
        ],
    )
    def test_blocks_unsafe_urls(self, url: str) -> None:
        with pytest.raises(WebBlockedError):
            validate_url(url, resolver=_public_resolver)

    @pytest.mark.parametrize(
        "ip_str",
        [
            "127.0.0.1",
            "127.0.0.2",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "::1",
            "fc00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
            "not-an-ip",
        ],
    )
    def test_is_blocked_ip_rejects_non_public(self, ip_str: str) -> None:
        assert is_blocked_ip(ip_str) is True

    @pytest.mark.parametrize("ip_str", ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"])
    def test_is_blocked_ip_allows_public(self, ip_str: str) -> None:
        assert is_blocked_ip(ip_str) is False

    def test_blocks_dns_resolving_to_mixed_public_and_private_ips(self) -> None:
        def mixed_resolver(host: str, port: int) -> list[str]:
            return ["93.184.216.34", "10.0.0.5"]

        with pytest.raises(WebBlockedError, match=re.escape("10.0.0.5")):
            validate_url("https://rebind.example.com/", resolver=mixed_resolver)

    def test_blocks_real_loopback_http_server(self, tmp_path: Path) -> None:
        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"secret loopback payload")

            def log_message(self, fmt: str, *args: object) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            tool = WebFetchTool()
            result = asyncio.run(
                tool.execute(
                    {"url": f"http://127.0.0.1:{port}/secret"},
                    ToolContext(workspace_root=tmp_path),
                )
            )
        finally:
            server.shutdown()
            server.server_close()

        assert result.startswith("Error:")
        assert "127.0.0.1" in result
        assert "secret loopback payload" not in result


class TestRedirectsAndBounds:
    def test_follows_valid_public_redirect_and_strips_auth_cross_origin(self) -> None:
        seen_headers: list[dict[str, str]] = []

        def transport(
            target: ValidatedTarget,
            method: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
            max_bytes: int,
        ) -> RawHTTPResponse:
            seen_headers.append(dict(headers))
            if target.hostname == "example.com":
                return RawHTTPResponse(
                    status=302,
                    reason="Found",
                    headers={"location": "https://other.example.org/final"},
                    body=b"",
                )
            return RawHTTPResponse(
                status=200,
                reason="OK",
                headers={"content-type": "text/plain"},
                body=b"arrived",
            )

        resp = fetch_url(
            "https://example.com/start",
            headers={"Authorization": "Bearer secret", "Cookie": "a=b"},
            resolver=_public_resolver,
            transport=transport,
        )
        assert resp.url == "https://other.example.org/final"
        assert resp.original_url == "https://example.com/start"
        assert resp.body == b"arrived"
        assert "Authorization" in seen_headers[0]
        assert "Authorization" not in seen_headers[1]
        assert "Cookie" not in seen_headers[1]

    def test_resolves_relative_redirect(self) -> None:
        def transport(
            target: ValidatedTarget,
            method: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
            max_bytes: int,
        ) -> RawHTTPResponse:
            if target.request_target == "/old":
                return RawHTTPResponse(
                    status=301,
                    reason="Moved Permanently",
                    headers={"location": "/new/page"},
                    body=b"",
                )
            return RawHTTPResponse(
                status=200,
                reason="OK",
                headers={"content-type": "text/plain"},
                body=b"new page",
            )

        resp = fetch_url(
            "https://example.com/old",
            resolver=_public_resolver,
            transport=transport,
        )
        assert resp.url == "https://example.com/new/page"
        assert resp.body == b"new page"

    @pytest.mark.parametrize(
        "target_location",
        [
            "http://127.0.0.1/admin",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
        ],
    )
    def test_blocks_unsafe_redirect_target(self, target_location: str) -> None:
        def resolver(host: str, port: int) -> list[str]:
            if host == "127.0.0.1":
                return ["127.0.0.1"]
            if host == "169.254.169.254":
                return ["169.254.169.254"]
            return ["93.184.216.34"]

        def transport(
            target: ValidatedTarget,
            method: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
            max_bytes: int,
        ) -> RawHTTPResponse:
            return RawHTTPResponse(
                status=302,
                reason="Found",
                headers={"location": target_location},
                body=b"",
            )

        with pytest.raises(WebBlockedError):
            fetch_url("https://example.com/go", resolver=resolver, transport=transport)

    def test_blocks_redirect_loop(self) -> None:
        def transport(
            target: ValidatedTarget,
            method: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
            max_bytes: int,
        ) -> RawHTTPResponse:
            return RawHTTPResponse(
                status=302,
                reason="Found",
                headers={"location": "https://example.com/loop"},
                body=b"",
            )

        with pytest.raises(WebRequestError, match="Too many redirects"):
            fetch_url(
                "https://example.com/loop",
                max_redirects=2,
                resolver=_public_resolver,
                transport=transport,
            )

    def test_gzip_bomb_capped_by_max_bytes(self) -> None:
        payload = gzip.compress(b"A" * 500_000)
        stream = io.BytesIO(payload)
        data, truncated = _read_bounded_body(
            stream,  # type: ignore[arg-type]
            max_bytes=1024,
            content_encoding="gzip",
            deadline=time.monotonic() + 5.0,
        )
        assert truncated is True
        assert len(data) == 1024
        assert data == b"A" * 1024

    def test_strips_custom_sensitive_headers_cross_origin(self) -> None:
        seen_headers: list[dict[str, str]] = []

        def transport(
            target: ValidatedTarget,
            method: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
            max_bytes: int,
        ) -> RawHTTPResponse:
            seen_headers.append(dict(headers))
            if target.hostname == "example.com":
                return RawHTTPResponse(
                    status=302,
                    reason="Found",
                    headers={"location": "https://other.example.org/final"},
                    body=b"",
                )
            return RawHTTPResponse(
                status=200,
                reason="OK",
                headers={"content-type": "text/plain"},
                body=b"ok",
            )

        fetch_url(
            "https://example.com/start",
            headers={"X-Custom-Token": "secret-val", "Accept": "text/plain"},
            sensitive_headers=("X-Custom-Token",),
            resolver=_public_resolver,
            transport=transport,
        )
        assert seen_headers[0]["X-Custom-Token"] == "secret-val"
        assert "X-Custom-Token" not in seen_headers[1]
        assert seen_headers[1]["Accept"] == "text/plain"

    def test_read_bounded_body_updates_socket_timeout_per_read(self) -> None:
        recorded_timeouts: list[float | None] = []

        class _FakeSocket:
            def settimeout(self, value: float | None) -> None:
                recorded_timeouts.append(value)

        class _SlowStream:
            def __init__(self) -> None:
                self._chunks = [b"hello ", b"world", b""]

            def read(self, _size: int) -> bytes:
                return self._chunks.pop(0)

        data, truncated = _read_bounded_body(
            _SlowStream(),  # type: ignore[arg-type]
            max_bytes=100,
            content_encoding="",
            deadline=time.monotonic() + 2.0,
            sock=_FakeSocket(),  # type: ignore[arg-type]
        )
        assert data == b"hello world"
        assert truncated is False
        assert len(recorded_timeouts) == 3
        assert all(t is not None and 0 < t <= 2.0 for t in recorded_timeouts)

    @pytest.mark.parametrize("bad_timeout", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
    def test_fetch_url_and_remaining_timeout_reject_non_finite(self, bad_timeout: float) -> None:
        with pytest.raises(ValueError, match="positive finite"):
            fetch_url("https://example.com", timeout=bad_timeout, resolver=_public_resolver)
        with pytest.raises(WebTimeoutError):
            _remaining_timeout(float("nan"))


class TestWebFetchTool:
    def test_html_json_plain_binary_and_errors(self, tmp_path: Path) -> None:
        ctx = ToolContext(workspace_root=tmp_path)

        def make_tool(status: int, content_type: str, body: bytes, *, truncated: bool = False):
            def transport(
                target: ValidatedTarget,
                method: str,
                headers: dict[str, str],
                req_body: bytes | None,
                timeout: float,
                max_bytes: int,
            ) -> RawHTTPResponse:
                return RawHTTPResponse(
                    status=status,
                    reason="OK" if status == 200 else "Not Found",
                    headers={"content-type": content_type},
                    body=body,
                    body_truncated=truncated,
                )

            return WebFetchTool(resolver=_public_resolver, transport=transport, max_bytes=100)

        html_out = asyncio.run(
            make_tool(
                200,
                "text/html; charset=utf-8",
                b"<html><head><title>T</title></head><body><h1>Hi</h1></body></html>",
            ).execute({"url": "https://example.com"}, ctx)
        )
        assert "URL: https://example.com" in html_out
        assert "Title: T" in html_out
        assert "# Hi" in html_out

        json_out = asyncio.run(
            make_tool(200, "application/json", json.dumps({"a": 1, "b": 2}).encode()).execute(
                {"url": "https://example.com/data"}, ctx
            )
        )
        assert '  "a": 1' in json_out

        text_out = asyncio.run(
            make_tool(200, "text/plain", b"x" * 200, truncated=True).execute(
                {"url": "https://example.com/big.txt", "max_chars": 50}, ctx
            )
        )
        assert "Truncated after 50 characters" in text_out
        assert "Response truncated at 100 bytes" in text_out

        bin_out = asyncio.run(
            make_tool(200, "image/png", b"\x89PNG\x00\x00").execute(
                {"url": "https://example.com/i.png"}, ctx
            )
        )
        assert bin_out.startswith("Binary content at https://example.com/i.png")

        err_out = asyncio.run(
            make_tool(404, "text/plain", b"missing").execute(
                {"url": "https://example.com/404"}, ctx
            )
        )
        assert err_out == "Error: HTTP 404 Not Found fetching https://example.com/404"

    def test_timeout_classification(self, tmp_path: Path) -> None:
        def raising_fetcher(*args: object, **kwargs: object) -> None:
            raise WebTimeoutError("deadline exceeded")

        tool = WebFetchTool(fetcher=raising_fetcher)  # type: ignore[arg-type]
        result = asyncio.run(
            tool.execute(
                {"url": "https://example.com", "timeout": 1.5}, ToolContext(workspace_root=tmp_path)
            )
        )
        assert result == "Error: web fetch timed out after 1.5s for https://example.com"
        assert classify_execution_result("WebFetch", result) == (True, "timeout")

    def test_invalid_arguments(self, tmp_path: Path) -> None:
        tool = WebFetchTool(resolver=_public_resolver)
        ctx = ToolContext(workspace_root=tmp_path)
        assert "must not be empty" in asyncio.run(tool.execute({"url": "  "}, ctx))
        assert "timeout must be a number" in asyncio.run(
            tool.execute({"url": "https://example.com", "timeout": True}, ctx)
        )
        assert "max_chars must be an integer" in asyncio.run(
            tool.execute({"url": "https://example.com", "max_chars": False}, ctx)
        )
        for bad_timeout in (float("nan"), float("inf"), float("-inf")):
            msg = asyncio.run(
                tool.execute({"url": "https://example.com", "timeout": bad_timeout}, ctx)
            )
            assert "between 0 (exclusive) and 60 seconds" in msg
