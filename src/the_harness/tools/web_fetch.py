from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.tools._html_markdown import html_to_markdown
from the_harness.tools._web_http import (
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    MAX_HTTP_TIMEOUT_SECONDS,
    MAX_REDIRECTS,
    MAX_RESPONSE_BYTES,
    HTTPResponseData,
    Resolver,
    Transport,
    WebBlockedError,
    WebRequestError,
    WebTimeoutError,
    fetch_url,
)
from the_harness.utils.text import MAX_OUTPUT_CHARS, require_str

if TYPE_CHECKING:
    from collections.abc import Callable

    from the_harness.tools.protocol import RiskTier, ToolContext

logger = logging.getLogger(__name__)

_HTML_MIME_TYPES: frozenset[str] = frozenset({"text/html", "application/xhtml+xml"})
_BINARY_MIME_PREFIXES: tuple[str, ...] = ("image/", "audio/", "video/", "font/")
_BINARY_MIME_TYPES: frozenset[str] = frozenset(
    {
        "application/octet-stream",
        "application/pdf",
        "application/zip",
        "application/gzip",
        "application/x-tar",
        "application/x-7z-compressed",
        "application/wasm",
    }
)


class WebFetchTool:
    """Read-only tool that fetches public HTTP(S) URLs and converts HTML to Markdown."""

    name: str = "WebFetch"
    description: str = (
        "Fetch a public HTTP or HTTPS URL and return HTML converted to clean Markdown "
        "(or plain text / pretty-printed JSON). Blocks local/private IPs and non-HTTP schemes."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The HTTP or HTTPS URL to fetch.",
            },
            "timeout": {
                "type": "number",
                "description": (
                    f"Request timeout in seconds (default {DEFAULT_HTTP_TIMEOUT_SECONDS:g}, "
                    f"max {MAX_HTTP_TIMEOUT_SECONDS:g})."
                ),
            },
            "max_chars": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_OUTPUT_CHARS,
                "description": (
                    f"Maximum characters of body text to return (default {MAX_OUTPUT_CHARS})."
                ),
            },
        },
        "required": ["url"],
    }

    def __init__(
        self,
        *,
        fetcher: Callable[..., HTTPResponseData] | None = None,
        resolver: Resolver | None = None,
        transport: Transport | None = None,
        max_bytes: int = MAX_RESPONSE_BYTES,
        max_redirects: int = MAX_REDIRECTS,
    ) -> None:
        self._fetcher = fetcher
        self._resolver = resolver
        self._transport = transport
        self._max_bytes = max_bytes
        self._max_redirects = max_redirects

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:  # noqa: ARG002
        """Fetch ``url`` off the event loop and format bounded Markdown/text output."""
        url = require_str(args, "url").strip()
        if not url:
            return "Error: url argument must not be empty"
        timeout, timeout_err = _parse_timeout(args)
        if timeout_err is not None:
            return timeout_err
        max_chars, chars_err = _parse_max_chars(args)
        if chars_err is not None:
            return chars_err
        assert timeout is not None and max_chars is not None
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._fetch_sync, url, timeout, max_chars),
                timeout=timeout,
            )
        except TimeoutError:
            return f"Error: web fetch timed out after {timeout:g}s for {url}"

    def _fetch_sync(self, url: str, timeout: float, max_chars: int) -> str:
        try:
            if self._fetcher is not None:
                resp = self._fetcher(
                    url,
                    timeout=timeout,
                    max_bytes=self._max_bytes,
                    max_redirects=self._max_redirects,
                )
            else:
                resp = fetch_url(
                    url,
                    timeout=timeout,
                    max_bytes=self._max_bytes,
                    max_redirects=self._max_redirects,
                    allow_private=False,
                    resolver=self._resolver,
                    transport=self._transport,
                )
        except WebTimeoutError:
            return f"Error: web fetch timed out after {timeout:g}s for {url}"
        except WebBlockedError as exc:
            logger.warning("WebFetch blocked %s: %s", url, exc)
            return f"Error: {exc}"
        except WebRequestError as exc:
            logger.warning("WebFetch failed for %s: %s", url, exc)
            return f"Error: web fetch failed for {url}: {exc}"

        if resp.status >= 400:
            reason = f" {resp.reason}" if resp.reason else ""
            return f"Error: HTTP {resp.status}{reason} fetching {resp.url}"
        return _format_response(resp, max_chars=max_chars, max_bytes=self._max_bytes)


def _format_response(resp: HTTPResponseData, *, max_chars: int, max_bytes: int) -> str:
    if _is_binary_response(resp):
        return (
            f"Binary content at {resp.url} "
            f"(Content-Type: {resp.content_type}, {len(resp.body):,} bytes). "
            "Contents not displayed."
        )
    decoded = _decode_body(resp.body, resp.charset)
    title = ""
    if resp.content_type in _HTML_MIME_TYPES:
        converted = html_to_markdown(decoded, base_url=resp.url)
        title = converted.title
        body = converted.markdown
    elif _is_json_mime(resp.content_type):
        body = _format_json(decoded)
    else:
        body = decoded

    header_lines = [f"URL: {resp.url}"]
    if resp.url != resp.original_url:
        header_lines.append(f"Redirected from: {resp.original_url}")
    reason = f" {resp.reason}" if resp.reason else ""
    header_lines.append(f"Status: {resp.status}{reason}")
    header_lines.append(f"Content-Type: {resp.content_type}")
    if title:
        header_lines.append(f"Title: {title}")

    body_text = _truncate_head(body, max_chars)
    notices: list[str] = []
    if resp.body_truncated:
        notices.append(f"[Response truncated at {max_bytes:,} bytes]")
    parts = ["\n".join(header_lines), "", body_text or "(empty response)"]
    if notices:
        parts.extend(["", "\n".join(notices)])
    return "\n".join(parts)


def _is_binary_response(resp: HTTPResponseData) -> bool:
    if resp.content_type in _BINARY_MIME_TYPES or resp.content_type.startswith(
        _BINARY_MIME_PREFIXES
    ):
        return True
    return b"\x00" in resp.body[:8_192]


def _is_json_mime(content_type: str) -> bool:
    return content_type == "application/json" or content_type.endswith("+json")


def _decode_body(raw: bytes, charset: str) -> str:
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _format_json(decoded: str) -> str:
    try:
        parsed = json.loads(decoded)
    except json.JSONDecodeError:
        return decoded
    return json.dumps(parsed, indent=2, ensure_ascii=False)


def _truncate_head(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n\n[Truncated after {max_chars} characters; {omitted} more characters omitted]"


def _parse_timeout(args: dict[str, Any]) -> tuple[float | None, str | None]:
    raw = args.get("timeout")
    if raw is None:
        return DEFAULT_HTTP_TIMEOUT_SECONDS, None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, "Error: timeout must be a number"
    value = float(raw)
    if not math.isfinite(value) or value <= 0 or value > MAX_HTTP_TIMEOUT_SECONDS:
        return (
            None,
            f"Error: timeout must be between 0 (exclusive) and {MAX_HTTP_TIMEOUT_SECONDS:g} seconds",
        )
    return value, None


def _parse_max_chars(args: dict[str, Any]) -> tuple[int | None, str | None]:
    raw = args.get("max_chars")
    if raw is None:
        return MAX_OUTPUT_CHARS, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None, "Error: max_chars must be an integer"
    if raw < 1 or raw > MAX_OUTPUT_CHARS:
        return None, f"Error: max_chars must be between 1 and {MAX_OUTPUT_CHARS}"
    return raw, None
