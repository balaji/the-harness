# Only needed for the LSP extension.
# You can ignore this file until you reach that extension.
"""Course-supplied LSP transport client. Document state belongs in your agent."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class LSPClient:
    """Course-supplied LSP HTTP transport client."""

    def __init__(self) -> None:
        self.url = os.environ["CODECRAFTERS_LSP_URL"]
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"Unsupported LSP URL scheme: {parsed.scheme!r}")
        self.extension_to_language = self.call("configuration", {})["extensionToLanguage"]

    @classmethod
    def from_environment(cls) -> LSPClient | None:
        """Create a client when ``CODECRAFTERS_LSP_URL`` is set."""
        if "CODECRAFTERS_LSP_URL" not in os.environ:
            return None
        return cls()

    def call(self, action: str, payload: dict[str, Any]) -> Any:
        """Send a JSON POST request to ``self.url/<action>``."""
        request = urllib.request.Request(  # noqa: S310
            self.url + "/" + action,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read().decode("utf-8")) from error

    def request(self, method: str, params: dict[str, Any]) -> Any:
        """Issue an LSP request."""
        return self.call("request", {"method": method, "params": params})

    def notify(self, method: str, params: dict[str, Any]) -> Any:
        """Send an LSP notification."""
        return self.call("notify", {"method": method, "params": params})

    def notifications(self, after: int = 0, timeout_ms: int = 0) -> Any:
        """Poll queued LSP notifications after ``after``."""
        return self.call("notifications", {"after": after, "timeoutMs": timeout_ms})
