from __future__ import annotations

import base64
import binascii
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_MAX_IMAGE_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_IMAGES_PER_MESSAGE = 10

SUPPORTED_IMAGE_MIME_TYPES: frozenset[str] = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp"}
)
SUPPORTED_IMAGE_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

ImageDetail = Literal["auto", "low", "high"]
VALID_IMAGE_DETAILS: frozenset[str] = frozenset({"auto", "low", "high"})

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8\xff"
_GIF_SIGNATURES = (b"GIF87a", b"GIF89a")
_DATA_URI_RE = re.compile(
    r"^data:(?P<mime>[a-zA-Z0-9.+/-]+);base64,(?P<data>.*)$",
    re.DOTALL,
)
_WHITESPACE_RE = re.compile(r"\s+")


class ImageValidationError(ValueError):
    """Raised when an image payload or data URI fails MIME, format, or size validation."""


@dataclass(frozen=True)
class ImagePayload:
    """Validated base64-encoded image ready for session blocks or API projection."""

    mime_type: str
    data_base64: str
    size_bytes: int
    label: str | None = None
    detail: ImageDetail = "auto"

    @property
    def data_uri(self) -> str:
        """Return the ``data:<mime>;base64,...`` URI for this image."""
        return build_image_data_uri(self.mime_type, self.data_base64)

    def format_summary(self) -> str:
        """Return a concise human-readable summary without raw base64 data."""
        size_label = format_byte_size(self.size_bytes)
        if self.label:
            return f"[Image: {self.label} ({self.mime_type}, {size_label})]"
        return f"[Image: {self.mime_type}, {size_label}]"


def sniff_image_mime(data: bytes) -> str | None:
    """Detect supported image MIME types from leading magic bytes."""
    if data.startswith(_PNG_SIGNATURE):
        return "image/png"
    if data.startswith(_JPEG_SIGNATURE):
        return "image/jpeg"
    if data.startswith(_GIF_SIGNATURES):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def image_mime_for_path(path: Path) -> str | None:
    """Return the expected supported MIME type for ``path`` based on extension."""
    return SUPPORTED_IMAGE_EXTENSIONS.get(path.suffix.lower())


def build_image_data_uri(mime_type: str, data_base64: str) -> str:
    """Format a base64 image data URI."""
    return f"data:{mime_type};base64,{data_base64}"


def format_byte_size(size_bytes: int) -> str:
    """Format a byte count concisely as bytes, KB, or MB."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def load_image_bytes(
    raw: bytes,
    *,
    mime_type: str | None = None,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    label: str | None = None,
    detail: ImageDetail = "auto",
) -> ImagePayload:
    """Validate raw image bytes and return a base64-encoded ``ImagePayload``."""
    _validate_max_bytes(max_bytes)
    _validate_detail(detail)
    if not raw:
        raise ImageValidationError("Image data is empty.")
    if len(raw) > max_bytes:
        raise ImageValidationError(
            f"Image size ({len(raw):,} bytes) exceeds maximum allowed ({max_bytes:,} bytes)."
        )
    detected_mime = sniff_image_mime(raw)
    if detected_mime is None:
        raise ImageValidationError(
            "Unsupported or invalid image format (expected PNG, JPEG, GIF, or WebP)."
        )
    if mime_type is not None:
        normalized = mime_type.strip().lower()
        if normalized not in SUPPORTED_IMAGE_MIME_TYPES:
            raise ImageValidationError(f"Unsupported image MIME type: {mime_type!r}")
        if normalized != detected_mime:
            raise ImageValidationError(
                f"Image MIME mismatch: expected {normalized}, detected {detected_mime}."
            )
    encoded = base64.b64encode(raw).decode("ascii")
    return ImagePayload(
        mime_type=detected_mime,
        data_base64=encoded,
        size_bytes=len(raw),
        label=label,
        detail=detail,
    )


def load_image_file(
    path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    label: str | None = None,
    detail: ImageDetail = "auto",
) -> ImagePayload:
    """Read, validate, and base64-encode a local image file with TOCTOU-safe size bounds."""
    _validate_max_bytes(max_bytes)
    _validate_detail(detail)
    if not path.exists():
        raise ImageValidationError(f"Image file not found: {path}")
    if path.is_dir():
        raise ImageValidationError(f"Path is a directory, not an image file: {path}")
    try:
        with path.open("rb") as handle:
            st = os.fstat(handle.fileno())
            if st.st_size == 0:
                raise ImageValidationError(f"Image file is empty: {label or path.name}")
            if st.st_size > max_bytes:
                raise ImageValidationError(
                    f"Image file ({st.st_size:,} bytes) exceeds maximum allowed "
                    f"({max_bytes:,} bytes)."
                )
            raw = handle.read(max_bytes + 1)
    except OSError as exc:
        raise ImageValidationError(
            f"Failed to read image file {label or path.name}: {exc}"
        ) from exc
    return load_image_bytes(
        raw,
        max_bytes=max_bytes,
        label=label if label is not None else path.name,
        detail=detail,
    )


def validate_image_data_uri(
    url: str,
    *,
    max_bytes: int | None = DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[str, str, int]:
    """Validate a base64 image data URI and return ``(mime_type, normalized_b64, size_bytes)``."""
    if not isinstance(url, str):
        raise ImageValidationError("Image data URI must be a string.")
    if max_bytes is not None:
        _validate_max_bytes(max_bytes)
    match = _DATA_URI_RE.match(url.strip())
    if match is None:
        raise ImageValidationError("Image URL must be a valid base64 data URI.")
    mime = match.group("mime").strip().lower()
    if mime not in SUPPORTED_IMAGE_MIME_TYPES:
        raise ImageValidationError(f"Unsupported image MIME type: {mime!r}")
    compact_b64 = _WHITESPACE_RE.sub("", match.group("data"))
    raw = _decode_and_check_base64(compact_b64, mime=mime, max_bytes=max_bytes)
    return mime, base64.b64encode(raw).decode("ascii"), len(raw)


def _decode_and_check_base64(
    compact_b64: str,
    *,
    mime: str,
    max_bytes: int | None,
) -> bytes:
    if not compact_b64:
        raise ImageValidationError("Image data URI payload is empty.")
    if max_bytes is not None and len(compact_b64) > ((max_bytes + 2) // 3) * 4:
        raise ImageValidationError(
            f"Encoded image exceeds maximum allowed size ({max_bytes:,} bytes)."
        )
    try:
        raw = base64.b64decode(compact_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError(f"Invalid base64 image payload: {exc}") from exc
    if not raw:
        raise ImageValidationError("Image data URI payload is empty.")
    if max_bytes is not None and len(raw) > max_bytes:
        raise ImageValidationError(
            f"Image size ({len(raw):,} bytes) exceeds maximum allowed ({max_bytes:,} bytes)."
        )
    detected = sniff_image_mime(raw)
    if detected != mime:
        raise ImageValidationError(
            f"Image MIME mismatch: declared {mime}, detected {detected or 'unknown'}."
        )
    return raw


def _validate_max_bytes(max_bytes: int) -> None:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ImageValidationError("max_bytes must be a positive integer.")


def _validate_detail(detail: str) -> None:
    if detail not in VALID_IMAGE_DETAILS:
        valid = ", ".join(sorted(VALID_IMAGE_DETAILS))
        raise ImageValidationError(f"Invalid image detail {detail!r}. Expected one of: {valid}.")
