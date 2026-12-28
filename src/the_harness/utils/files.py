import contextlib
import difflib
import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from the_harness.utils.text import truncate_output

DIFF_CONTEXT_LINES = 3
_HASH_CHUNK_BYTES = 65_536
_EXEMPT_ENV_NAMES: frozenset[str] = frozenset({".env.example", ".env.sample", ".env.template"})


@dataclass(frozen=True)
class FileSnapshot:
    """Recorded filesystem metadata and content hash for stale-read detection."""

    mtime_ns: int
    size: int
    sha256: str


def resolve_tool_path(file_path: str, workspace_root: Path) -> Path:
    """Resolve ``file_path`` relative to ``workspace_root`` with ``~`` expansion."""
    return (workspace_root / Path(file_path).expanduser()).resolve()


def is_sensitive_path(resolved_path: Path) -> bool:
    """Return ``True`` when ``resolved_path`` matches a protected secret path."""
    # Compute dynamically so runtime HOME changes and OS symlinks resolve accurately.
    ssh_dir = (Path.home() / ".ssh").resolve()
    if resolved_path.is_relative_to(ssh_dir):
        return True
    name = resolved_path.name.lower()
    if name in _EXEMPT_ENV_NAMES:
        return False
    return name == ".env" or name.startswith(".env.") or name.endswith((".pem", ".key"))


def display_path(target: Path, workspace_root: Path) -> str:
    """Return a POSIX path relative to ``workspace_root`` when inside it."""
    try:
        return target.relative_to(workspace_root.resolve()).as_posix()
    except ValueError:
        return str(target)


def sha256_bytes(data: bytes) -> str:
    """Return the hex-encoded SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def capture_file_snapshot(target: Path, raw: bytes | None = None) -> FileSnapshot:
    """Capture ``mtime_ns``, ``size``, and SHA-256 digest for ``target``."""
    st = target.stat()
    if raw is not None:
        digest = sha256_bytes(raw)
    else:
        hasher = hashlib.sha256()
        with target.open("rb") as handle:
            while chunk := handle.read(_HASH_CHUNK_BYTES):
                hasher.update(chunk)
        digest = hasher.hexdigest()
    return FileSnapshot(mtime_ns=st.st_mtime_ns, size=st.st_size, sha256=digest)


def atomic_write_bytes(target: Path, data: bytes, mode: int) -> None:
    """Atomically write raw bytes to ``target`` while preserving ``mode``."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        tmp_path.chmod(mode)
        tmp_path.replace(target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def atomic_write_text(target: Path, content: str, mode: int) -> None:
    """Atomically write UTF-8 text to ``target`` while preserving ``mode``."""
    atomic_write_bytes(target, content.encode("utf-8"), mode)


def build_unified_diff(old_text: str, new_text: str, display: str, header: str) -> str:
    """Format a truncated unified diff between ``old_text`` and ``new_text``."""
    diff_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{display}",
        tofile=f"b/{display}",
        n=DIFF_CONTEXT_LINES,
    )
    normalized: list[str] = []
    for line in diff_lines:
        if line.endswith("\r\n"):
            normalized.append(line[:-2] + "\n")
        elif line.endswith("\n"):
            normalized.append(line)
        else:
            normalized.append(f"{line}\n\\ No newline at end of file\n")
    body = "".join(normalized).rstrip("\n")
    return truncate_output(f"{header}\n{body}" if body else header)
