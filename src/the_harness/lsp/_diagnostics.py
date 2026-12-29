from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from the_harness.lsp.protocol import LSPClientProtocol


def record_diagnostic_notification(
    notification: dict[str, Any],
    latest: dict[str, list[dict[str, Any]]],
    dirty: dict[str, tuple[str, int]],
    opened_versions: Mapping[str, int],
) -> None:
    """Process one LSP notification, updating ``latest`` diagnostics and ``dirty`` URIs."""
    if notification.get("method") != "textDocument/publishDiagnostics":
        return
    params = notification.get("params") or {}
    uri = params.get("uri")
    if not isinstance(uri, str) or not uri:
        return
    version = params.get("version")
    expected_version = opened_versions.get(uri)
    if version is not None and expected_version is not None and version != expected_version:
        return
    diagnostics = params.get("diagnostics") or []
    latest[uri] = diagnostics if isinstance(diagnostics, list) else []
    dirty_entry = dirty.get(uri)
    if dirty_entry is not None and (version is None or version == dirty_entry[1]):
        dirty.pop(uri, None)


def drain_clients_into(
    clients: Iterable[LSPClientProtocol],
    latest: dict[str, list[dict[str, Any]]],
    dirty: dict[str, tuple[str, int]],
    opened_versions: Mapping[str, int],
) -> None:
    """Drain queued notifications from ``clients`` into ``latest``."""
    for client in clients:
        for notification in client.drain_notifications():
            record_diagnostic_notification(notification, latest, dirty, opened_versions)


def wait_for_dirty_diagnostics(
    clients_to_wait: list[LSPClientProtocol],
    dirty: dict[str, tuple[str, int]],
    wait_seconds: float,
    on_ready: Any,
) -> None:
    """Wait up to ``wait_seconds`` for notifications on ``clients_to_wait`` while ``dirty``."""
    deadline = time.monotonic() + wait_seconds
    while dirty and time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        slice_timeout = min(remaining, 0.2)
        for client in clients_to_wait:
            if not dirty:
                break
            if client.wait_for_notifications(slice_timeout):
                on_ready()
            elif time.monotonic() >= deadline:
                break
