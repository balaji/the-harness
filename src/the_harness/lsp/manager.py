from __future__ import annotations

import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from the_harness.lsp._diagnostics import drain_clients_into, wait_for_dirty_diagnostics
from the_harness.lsp.protocol import (
    LSPCapabilityError,
    LSPClientProtocol,
    LSPError,
    LSPUnavailableError,
)
from the_harness.lsp.servers import LSPServerSpec, build_server_specs, resolve_command
from the_harness.lsp.stdio_client import DEFAULT_REQUEST_TIMEOUT, StdioLSPClient

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)
DEFAULT_DIAGNOSTICS_WAIT_SECONDS = 1.5
MAX_SERVER_RESTARTS = 1
MAX_SCAN_FILES = 10_000
_SKIP_SCAN_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "target",
        "dist",
        "build",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)

type ClientFactory = Callable[[LSPServerSpec, Path, float], LSPClientProtocol]


@dataclass(frozen=True)
class _OpenedDocument:
    server_name: str
    version: int
    sha256: str


class LSPManager:
    """Lazily manages stdio LSP server subprocesses and document sync per workspace."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        servers: Mapping[str, LSPServerSpec] | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        diagnostics_wait_seconds: float = DEFAULT_DIAGNOSTICS_WAIT_SECONDS,
        client_factory: ClientFactory | None = None,
    ) -> None:
        self._workspace_root = workspace_root.resolve()
        self._servers = dict(servers) if servers is not None else build_server_specs()
        self._request_timeout = request_timeout
        self._diagnostics_wait_seconds = diagnostics_wait_seconds
        self._client_factory = client_factory
        self._ext_map = _build_extension_index(self._servers)
        self._lock = threading.RLock()
        self._clients: dict[str, LSPClientProtocol] = {}
        self._opened: dict[str, _OpenedDocument] = {}
        self._dirty_uris: dict[str, tuple[str, int]] = {}
        self._unavailable: set[str] = set()
        self._restarts: dict[str, int] = {}

    @property
    def opened(self) -> dict[str, int]:
        """Return a snapshot mapping opened document URIs to their synced versions."""
        with self._lock:
            return {uri: doc.version for uri, doc in self._opened.items()}

    def request(
        self,
        file_path: Path,
        method: str,
        params: dict[str, Any],
        *,
        required_provider: str | None = None,
    ) -> Any:
        """Ensure ``file_path`` is synced and send ``method`` to its owning LSP server."""
        resolved = file_path.resolve()
        client, server_name = self._require_synced_client(resolved, mark_dirty=False)
        _require_provider(client, server_name, required_provider)
        return client.request(method, params, timeout=self._request_timeout)

    def workspace_request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        file_path: Path | None = None,
        required_provider: str | None = None,
    ) -> dict[str, Any]:
        """Send a workspace-scoped request to one hinted server or all relevant servers.

        When ``file_path`` is provided, the request is routed to that file's owning server
        and unavailable servers or missing capabilities raise. Otherwise the request fans
        out across running servers and enabled servers that match workspace file
        extensions, skipping servers that are unavailable or lack ``required_provider``.
        Returns a mapping of server name to response.
        """
        if file_path is not None:
            resolved = file_path.resolve()
            client, server_name = self._require_synced_client(resolved, mark_dirty=False)
            _require_provider(client, server_name, required_provider)
            return {server_name: client.request(method, params, timeout=self._request_timeout)}
        return self._workspace_fanout(method, params, required_provider=required_provider)

    def _workspace_fanout(
        self,
        method: str,
        params: dict[str, Any],
        *,
        required_provider: str | None,
    ) -> dict[str, Any]:
        candidates = self._workspace_server_names()
        if not candidates:
            raise LSPUnavailableError(
                "No enabled LSP server matches files in this workspace. "
                "Pass a filePath hint or use Grep/Read instead."
            )
        results: dict[str, Any] = {}
        unsupported: list[str] = []
        last_error: LSPError | None = None
        for server_name in candidates:
            with self._lock:
                client = self._get_or_start_client(server_name)
            if client is None:
                continue
            try:
                _require_provider(client, server_name, required_provider)
                results[server_name] = client.request(method, params, timeout=self._request_timeout)
            except LSPCapabilityError:
                unsupported.append(server_name)
            except LSPError as exc:
                last_error = exc
                logger.warning("LSP %s failed on server '%s': %s", method, server_name, exc)
        if results:
            return results
        if unsupported:
            raise LSPCapabilityError(
                ", ".join(repr(name) for name in unsupported), required_provider or ""
            )
        if last_error is not None:
            raise last_error
        raise LSPUnavailableError("No LSP server is available to handle this request")

    def _workspace_server_names(self) -> list[str]:
        extensions = _workspace_extensions(self._workspace_root)
        names: list[str] = []
        for server_name, spec in self._servers.items():
            if not spec.enabled or server_name in self._unavailable:
                continue
            client = self._clients.get(server_name)
            running = client is not None and client.is_alive
            if running or any(ext in extensions for ext in spec.extension_to_language):
                names.append(server_name)
        return names

    def notify_document_change(self, file_path: Path) -> None:
        """Sync a created or modified file with its LSP server and mark it for diagnostics."""
        resolved = file_path.resolve()
        if not resolved.is_file():
            return
        with self._lock:
            entry = self._ext_map.get(resolved.suffix.lower())
            if entry is None:
                return
            server_name, language_id = entry
            client = self._get_or_start_client(server_name)
            if client is None:
                return
            self._sync_document(client, server_name, language_id, resolved, mark_dirty=True)

    def notify_document_close(self, file_path: Path) -> None:
        """Send ``textDocument/didClose`` if ``file_path`` is currently open in a server."""
        uri = file_path.resolve().as_uri()
        with self._lock:
            doc = self._opened.pop(uri, None)
            self._dirty_uris.pop(uri, None)
            if doc is None:
                return
            client = self._clients.get(doc.server_name)
            if client is not None and client.is_alive:
                client.notify("textDocument/didClose", {"textDocument": {"uri": uri}})

    def drain_diagnostics(self) -> dict[str, list[dict[str, Any]]]:
        """Collect latest diagnostics across servers, waiting briefly for dirty URIs."""
        latest: dict[str, list[dict[str, Any]]] = {}
        with self._lock:
            dirty = dict(self._dirty_uris)
            self._drain_locked(latest, dirty)
            clients_to_wait = [
                self._clients[name]
                for name in {sn for sn, _ in dirty.values()}
                if name in self._clients and self._clients[name].is_alive
            ]
        if dirty and clients_to_wait and self._diagnostics_wait_seconds > 0:

            def _flush() -> None:
                with self._lock:
                    self._drain_locked(latest, dirty)

            wait_for_dirty_diagnostics(
                clients_to_wait, dirty, self._diagnostics_wait_seconds, _flush
            )
        with self._lock:
            for uri, marker in dirty.items():
                if self._dirty_uris.get(uri) == marker:
                    self._dirty_uris.pop(uri, None)
        return latest

    def close(self) -> None:
        """Shut down all running LSP server subprocesses and clear state."""
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
            self._opened.clear()
            self._dirty_uris.clear()
        for client in clients:
            try:
                client.close()
            except (LSPError, OSError) as exc:
                logger.debug("Error closing LSP client: %s", exc)

    def _drain_locked(
        self,
        latest: dict[str, list[dict[str, Any]]],
        dirty: dict[str, tuple[str, int]],
    ) -> None:
        versions = {uri: doc.version for uri, doc in self._opened.items()}
        drain_clients_into(self._clients.values(), latest, dirty, versions)

    def _require_synced_client(
        self, resolved: Path, *, mark_dirty: bool
    ) -> tuple[LSPClientProtocol, str]:
        with self._lock:
            entry = self._ext_map.get(resolved.suffix.lower())
            if entry is None:
                raise LSPUnavailableError(
                    f"No LSP server configured for extension '{resolved.suffix}'"
                )
            server_name, language_id = entry
            client = self._get_or_start_client(server_name)
            if client is None:
                spec = self._servers[server_name]
                candidates = ", ".join(cmd[0] for cmd in spec.commands if cmd)
                raise LSPUnavailableError(
                    f"LSP server '{server_name}' is unavailable (tried: {candidates})"
                )
            self._sync_document(client, server_name, language_id, resolved, mark_dirty=mark_dirty)
            return client, server_name

    def _get_or_start_client(self, server_name: str) -> LSPClientProtocol | None:
        spec = self._servers.get(server_name)
        if spec is None or not spec.enabled or server_name in self._unavailable:
            return None
        existing = self._clients.get(server_name)
        if existing is not None:
            if existing.is_alive:
                return existing
            self._drop_dead_client(server_name, existing)
        if self._restarts.get(server_name, 0) > MAX_SERVER_RESTARTS:
            return None
        return self._start_client(server_name, spec)

    def _drop_dead_client(self, server_name: str, client: LSPClientProtocol) -> None:
        self._clients.pop(server_name, None)
        for uri in [u for u, doc in self._opened.items() if doc.server_name == server_name]:
            self._opened.pop(uri, None)
            self._dirty_uris.pop(uri, None)
        self._restarts[server_name] = self._restarts.get(server_name, 0) + 1
        logger.warning(
            "LSP server '%s' exited unexpectedly (restart %d/%d)",
            server_name,
            self._restarts[server_name],
            MAX_SERVER_RESTARTS,
        )
        client.close()

    def _start_client(self, server_name: str, spec: LSPServerSpec) -> LSPClientProtocol | None:
        try:
            if self._client_factory is not None:
                client = self._client_factory(spec, self._workspace_root, self._request_timeout)
            else:
                resolved_cmd = resolve_command(spec.commands)
                if resolved_cmd is None:
                    self._unavailable.add(server_name)
                    logger.info(
                        "LSP server '%s' not found on PATH; disabling for this session",
                        server_name,
                    )
                    return None
                client = StdioLSPClient(
                    resolved_cmd,
                    self._workspace_root,
                    name=server_name,
                    initialization_options=spec.initialization_options,
                    request_timeout=self._request_timeout,
                )
                logger.info("LSP server '%s' started (%s)", server_name, " ".join(resolved_cmd))
        except (LSPError, OSError) as exc:
            self._unavailable.add(server_name)
            logger.warning("Failed to start LSP server '%s': %s", server_name, exc)
            return None
        self._clients[server_name] = client
        return client

    def _sync_document(
        self,
        client: LSPClientProtocol,
        server_name: str,
        language_id: str,
        resolved: Path,
        *,
        mark_dirty: bool,
    ) -> None:
        text = _read_text(resolved)
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
        uri = resolved.as_uri()
        current = self._opened.get(uri)
        if current is None or current.server_name != server_name:
            version = 1
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": language_id,
                        "version": version,
                        "text": text,
                    }
                },
            )
            self._opened[uri] = _OpenedDocument(server_name, version, digest)
        elif current.sha256 != digest:
            version = current.version + 1
            client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": version},
                    "contentChanges": [{"text": text}],
                },
            )
            if mark_dirty:
                client.notify("textDocument/didSave", {"textDocument": {"uri": uri}})
            self._opened[uri] = _OpenedDocument(server_name, version, digest)
        else:
            version = current.version
        if mark_dirty:
            self._dirty_uris[uri] = (server_name, version)


def _build_extension_index(servers: Mapping[str, LSPServerSpec]) -> dict[str, tuple[str, str]]:
    index: dict[str, tuple[str, str]] = {}
    for name, spec in servers.items():
        if not spec.enabled:
            continue
        for ext, language_id in spec.extension_to_language.items():
            normalized = ext.lower()
            if normalized not in index:
                index[normalized] = (name, language_id)
    return index


def _read_text(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _require_provider(
    client: LSPClientProtocol,
    server_name: str,
    provider: str | None,
) -> None:
    if provider is None:
        return
    capabilities = getattr(client, "capabilities", None)
    if capabilities is None:
        return
    if not isinstance(capabilities, dict) or provider not in capabilities:
        raise LSPCapabilityError(repr(server_name), provider)
    value = capabilities[provider]
    if value is False or value is None:
        raise LSPCapabilityError(repr(server_name), provider)


def _workspace_extensions(root: Path) -> set[str]:
    extensions: set[str] = set()
    seen = 0
    for _dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name for name in dirnames if name not in _SKIP_SCAN_DIRS and not name.startswith(".")
        ]
        for name in filenames:
            seen += 1
            if seen > MAX_SCAN_FILES:
                return extensions
            suffix = Path(name).suffix.lower()
            if suffix:
                extensions.add(suffix)
    return extensions
