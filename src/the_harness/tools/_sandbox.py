from __future__ import annotations

import logging
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

SandboxMissingBinaryPolicy = Literal["error", "warn"]

DEFAULT_SANDBOX_SHELL = "/bin/sh"
SANDBOX_WARNING_PREFIX = "[Warning: OS sandbox unavailable"
_TMP_ROOT = Path("/tmp")  # noqa: S108
_DEV_WRITE_CLAUSES: tuple[str, ...] = (
    '    (literal "/dev/null")',
    '    (literal "/dev/zero")',
    '    (literal "/dev/tty")',
    '    (literal "/dev/dtracehelper")',
    '    (literal "/dev/stdout")',
    '    (literal "/dev/stderr")',
    '    (regex #"^/dev/tty")',
    '    (regex #"^/dev/fd/")',
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SandboxSpec:
    """Resolved OS-level sandbox settings passed through ``ToolContext``."""

    enabled: bool = False
    allow_network: bool = False
    writable_paths: tuple[Path, ...] = ()
    on_missing_binary: SandboxMissingBinaryPolicy = "error"


@dataclass(frozen=True)
class SandboxResolution:
    """Result of preparing OS-level sandbox wrapping for a shell command."""

    argv: tuple[str, ...] | None
    env: dict[str, str] | None = None
    warning: str | None = None
    error: str | None = None


def resolve_sandbox_binary(
    *,
    platform: str | None = None,
    which: Callable[[str], str | None] | None = None,
) -> tuple[str | None, str]:
    """Return ``(resolved_binary_path, expected_binary_name)`` for the host platform."""
    target_os = sys.platform if platform is None else platform
    resolver = shutil.which if which is None else which
    if target_os == "darwin":
        return resolver("sandbox-exec"), "sandbox-exec"
    if target_os.startswith("linux"):
        return resolver("bwrap"), "bwrap"
    return None, "unsupported"


def build_seatbelt_profile(
    workspace_root: Path,
    *,
    allow_network: bool = False,
    writable_paths: Sequence[Path] = (),
) -> str:
    """Build a macOS Seatbelt (SBPL) profile restricting writes and optionally network."""
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        "(allow file-write*",
        *_DEV_WRITE_CLAUSES,
    ]
    lines.extend(
        f'    (subpath "{_escape_sbpl_string(str(target))}")'
        for target in _collect_writable_roots(workspace_root, writable_paths)
    )
    lines.append(")")
    if not allow_network:
        lines.append("(deny network*)")
    return "\n".join(lines)


def build_bwrap_args(  # noqa: PLR0913
    command: str,
    workspace_root: Path,
    cwd: Path,
    *,
    binary: str = "bwrap",
    allow_network: bool = False,
    writable_paths: Sequence[Path] = (),
    shell: str = DEFAULT_SANDBOX_SHELL,
) -> list[str]:
    """Build a Linux ``bubblewrap`` argv list isolating writes and optionally network."""
    resolved_workspace = workspace_root.resolve()
    resolved_cwd = cwd.resolve()
    argv = [
        binary,
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
    ]
    bound: set[Path] = set()
    if _TMP_ROOT.exists():
        resolved_tmp = _TMP_ROOT.resolve()
        argv.extend(["--bind", str(resolved_tmp), str(_TMP_ROOT)])
        bound.add(resolved_tmp)
    if resolved_workspace.exists():
        argv.extend(["--bind", str(resolved_workspace), str(resolved_workspace)])
        bound.add(resolved_workspace)
    for raw_path in writable_paths:
        target = _resolve_extra_path(raw_path, resolved_workspace)
        if target in bound or not target.exists():
            continue
        argv.extend(["--bind", str(target), str(target)])
        bound.add(target)
    if not allow_network:
        argv.append("--unshare-net")
    # Omit --new-session so run_shell_process's process-group SIGKILL still reaps children.
    argv.extend(
        [
            "--die-with-parent",
            "--chdir",
            str(resolved_cwd),
            "--",
            shell,
            "-c",
            command,
        ]
    )
    return argv


def build_sandbox_env(
    workspace_root: Path,
    *,
    writable_paths: Sequence[Path] = (),
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """Override ``TMPDIR`` to ``/tmp`` when the host temp dir sits outside writable roots."""
    source = os.environ if base_env is None else base_env
    raw_tmpdir = source.get("TMPDIR", "").strip()
    if not raw_tmpdir:
        return None
    tmp_path = Path(raw_tmpdir).expanduser().resolve()
    roots = _collect_writable_roots(workspace_root, writable_paths)
    if any(tmp_path == root or tmp_path.is_relative_to(root) for root in roots):
        return None
    env = dict(source)
    env["TMPDIR"] = str(_TMP_ROOT)
    return env


def prepare_sandbox_execution(  # noqa: PLR0913
    command: str,
    workspace_root: Path,
    cwd: Path,
    spec: SandboxSpec,
    *,
    platform: str | None = None,
    which: Callable[[str], str | None] | None = None,
    shell: str = DEFAULT_SANDBOX_SHELL,
    base_env: Mapping[str, str] | None = None,
) -> SandboxResolution:
    """Prepare wrapped argv and env for ``command``, or report missing-binary error/warning."""
    if not spec.enabled:
        return SandboxResolution(argv=None)

    target_os = sys.platform if platform is None else platform
    binary, expected = resolve_sandbox_binary(platform=target_os, which=which)
    if binary is None:
        return _handle_missing_binary(expected, target_os, spec.on_missing_binary)

    try:
        env = build_sandbox_env(
            workspace_root,
            writable_paths=spec.writable_paths,
            base_env=base_env,
        )
        if target_os == "darwin":
            profile = build_seatbelt_profile(
                workspace_root,
                allow_network=spec.allow_network,
                writable_paths=spec.writable_paths,
            )
            return SandboxResolution(
                argv=(binary, "-p", profile, "--", shell, "-c", command),
                env=env,
            )
        argv = build_bwrap_args(
            command,
            workspace_root,
            cwd,
            binary=binary,
            allow_network=spec.allow_network,
            writable_paths=spec.writable_paths,
            shell=shell,
        )
        return SandboxResolution(argv=tuple(argv), env=env)
    except ValueError as exc:
        return SandboxResolution(argv=None, error=f"Error: {exc}")


def _handle_missing_binary(
    expected: str,
    target_os: str,
    policy: SandboxMissingBinaryPolicy,
) -> SandboxResolution:
    if expected == "unsupported":
        detail = f"OS sandboxing is not supported on platform '{target_os}'"
    else:
        detail = f"required sandbox binary '{expected}' is not available on '{target_os}'"
    if policy == "warn":
        warning = f"{SANDBOX_WARNING_PREFIX} ({detail}); command executed unsandboxed]"
        logger.warning("OS sandbox unavailable (%s); running command unsandboxed", detail)
        return SandboxResolution(argv=None, warning=warning)
    if expected == "unsupported":
        return SandboxResolution(
            argv=None,
            error=(
                f'Error: {detail}. Configure [sandbox] on_missing_binary = "warn", '
                "pass --no-sandbox, or request unsandboxed escalation."
            ),
        )
    return SandboxResolution(
        argv=None,
        error=(
            f"Error: OS sandboxing is enabled, but {detail}. Install '{expected}', "
            'configure [sandbox] on_missing_binary = "warn", pass --no-sandbox, '
            "or request unsandboxed escalation."
        ),
    )


def _collect_writable_roots(workspace_root: Path, writable_paths: Sequence[Path]) -> list[Path]:
    resolved_workspace = workspace_root.resolve()
    candidates = [workspace_root, resolved_workspace, _TMP_ROOT, _TMP_ROOT.resolve()]
    for raw_path in writable_paths:
        expanded = _expand_extra_path(raw_path, resolved_workspace)
        candidates.append(expanded)
        candidates.append(expanded.resolve())
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered


def _expand_extra_path(raw_path: Path, resolved_workspace: Path) -> Path:
    expanded = raw_path.expanduser()
    target = expanded if expanded.is_absolute() else resolved_workspace / expanded
    resolved = target.resolve()
    if resolved == Path(resolved.anchor):
        raise ValueError(f"Sandbox writable_paths must not include filesystem root: {raw_path}")
    return target


def _resolve_extra_path(raw_path: Path, resolved_workspace: Path) -> Path:
    return _expand_extra_path(raw_path, resolved_workspace).resolve()


def _escape_sbpl_string(value: str) -> str:
    if "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError(f"Unsupported control character in sandbox path: {value!r}")
    return value.replace("\\", "\\\\").replace('"', '\\"')
