import difflib
import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from the_harness.utils.string_utils import truncate_output

DIFF_CONTEXT_LINES = 3
_HASH_CHUNK_BYTES = 65_536


@dataclass(frozen=True)
class FileSnapshot:
    """Recorded filesystem metadata and content hash for stale-read detection."""

    mtime_ns: int
    size: int
    sha256: str


def resolve_tool_path(file_path: str, workspace_root: Path) -> Path:
    """Resolve ``file_path`` relative to ``workspace_root`` with ``~`` expansion."""
    return (workspace_root / Path(file_path).expanduser()).resolve()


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
        with open(target, "rb") as handle:
            while chunk := handle.read(_HASH_CHUNK_BYTES):
                hasher.update(chunk)
        digest = hasher.hexdigest()
    return FileSnapshot(mtime_ns=st.st_mtime_ns, size=st.st_size, sha256=digest)


def atomic_write_text(target: Path, content: str, mode: int) -> None:
    """Atomically write UTF-8 text to ``target`` while preserving ``mode``."""
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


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
