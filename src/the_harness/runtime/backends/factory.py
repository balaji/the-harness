from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from the_harness.runtime.backends.agy_acp import AgyAcpBackend
from the_harness.runtime.backends.protocol import AgentBackend, BackendError

if TYPE_CHECKING:
    from pathlib import Path

    from the_harness.config import Config, TransportKind
    from the_harness.runtime.permissions import PermissionPolicy
    from the_harness.runtime.user_input import UserInputCallback

BackendBuilder = Callable[..., AgentBackend]

_CLI_BACKEND_BUILDERS: dict[TransportKind, BackendBuilder] = {
    "agy_acp": AgyAcpBackend,
}


def create_cli_backend(  # noqa: PLR0913
    config: Config,
    *,
    workspace_root: Path,
    permission_policy: PermissionPolicy,
    user_input_callback: UserInputCallback | None = None,
    max_turns: int | None = None,
    skip_preflight: bool = False,
) -> AgentBackend:
    """Instantiate the registered CLI agent backend for ``config.transport``."""
    builder = _CLI_BACKEND_BUILDERS.get(config.transport)
    if builder is None:
        raise BackendError(
            f"Unsupported CLI backend transport '{config.transport}' for provider '{config.provider}'."
        )
    return builder(
        config,
        workspace_root=workspace_root,
        permission_policy=permission_policy,
        user_input_callback=user_input_callback,
        max_turns=max_turns,
        skip_preflight=skip_preflight,
    )
