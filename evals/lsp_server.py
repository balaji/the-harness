from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

RequestHandler = Callable[[str, dict[str, Any]], Any]
NotifyHandler = Callable[[str, dict[str, Any]], list[dict[str, Any]] | None]

_DEFAULT_EXTENSIONS = {".py": "python"}


class LocalLSPServer:
    """In-process HTTP server implementing the ``LSPClient`` transport protocol."""

    def __init__(
        self,
        *,
        on_request: RequestHandler | None = None,
        on_notify: NotifyHandler | None = None,
        extension_to_language: dict[str, str] | None = None,
    ) -> None:
        self._on_request = on_request
        self._on_notify = on_notify
        self._extensions = dict(extension_to_language or _DEFAULT_EXTENSIONS)
        self._lock = threading.Lock()
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.notifications: list[tuple[str, dict[str, Any]]] = []
        self.published: list[dict[str, Any]] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._build_handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    @property
    def url(self) -> str:
        """Base HTTP URL bound by this server."""
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                response = outer._dispatch(self.path, payload)
                body = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        return _Handler

    def _dispatch(self, path: str, payload: dict[str, Any]) -> Any:
        if path == "/configuration":
            return {"extensionToLanguage": self._extensions}
        if path == "/request":
            return self._handle_request(payload)
        if path == "/notify":
            return self._handle_notify(payload)
        if path == "/notifications":
            return self._handle_poll(payload)
        return {}

    def _handle_request(self, payload: dict[str, Any]) -> Any:
        method = str(payload.get("method", ""))
        params = dict(payload.get("params") or {})
        with self._lock:
            self.requests.append((method, params))
        if self._on_request is None:
            return None
        return self._on_request(method, params)

    def _handle_notify(self, payload: dict[str, Any]) -> dict[str, Any]:
        method = str(payload.get("method", ""))
        params = dict(payload.get("params") or {})
        with self._lock:
            self.notifications.append((method, params))
        if self._on_notify is not None:
            emitted = self._on_notify(method, params)
            if emitted:
                with self._lock:
                    self.published.extend(emitted)
        return {}

    def _handle_poll(self, payload: dict[str, Any]) -> dict[str, Any]:
        after = int(payload.get("after", 0))
        with self._lock:
            return {
                "cursor": len(self.published),
                "notifications": list(self.published[after:]),
            }
