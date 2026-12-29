from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from the_harness.utils.images import (
    DEFAULT_MAX_IMAGE_BYTES,
    SUPPORTED_IMAGE_MIME_TYPES,
    VALID_IMAGE_DETAILS,
    ImageDetail,
    ImagePayload,
    ImageValidationError,
    build_image_data_uri,
    format_byte_size,
    validate_image_data_uri,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class TextBlock:
    """Canonical plain-text content block inside a multimodal message."""

    text: str
    type: Literal["text"] = "text"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the text block to a JSON-compatible dictionary."""
        return {"type": self.type, "text": self.text}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TextBlock:
        """Deserialize a text block from a dictionary."""
        text = data.get("text")
        if not isinstance(text, str):
            raise TypeError("Text content block 'text' must be a string")
        return cls(text=text)


@dataclass(frozen=True)
class ImageBlock:
    """Canonical validated base64 image block inside a multimodal message."""

    mime_type: str
    data_base64: str
    size_bytes: int = 0
    label: str | None = None
    detail: ImageDetail = "auto"
    type: Literal["image"] = "image"

    def __post_init__(self) -> None:
        if self.mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
            raise ImageValidationError(f"Unsupported image MIME type: {self.mime_type!r}")
        if self.detail not in VALID_IMAGE_DETAILS:
            raise ImageValidationError(f"Invalid image detail: {self.detail!r}")
        if not isinstance(self.data_base64, str) or not self.data_base64:
            raise ImageValidationError("Image data_base64 must be a non-empty string.")
        if isinstance(self.size_bytes, bool) or self.size_bytes < 0:
            raise ImageValidationError("Image size_bytes must be a non-negative integer.")

    @property
    def data_uri(self) -> str:
        """Return the ``data:<mime>;base64,...`` URI for API projection."""
        return build_image_data_uri(self.mime_type, self.data_base64)

    def format_summary(self) -> str:
        """Return a human-readable summary string without base64 payload data."""
        size_label = format_byte_size(self.size_bytes)
        if self.label:
            return f"[Image: {self.label} ({self.mime_type}, {size_label})]"
        return f"[Image: {self.mime_type}, {size_label}]"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the image block to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "type": self.type,
            "mime_type": self.mime_type,
            "data_base64": self.data_base64,
            "size_bytes": self.size_bytes,
        }
        if self.label is not None:
            data["label"] = self.label
        if self.detail != "auto":
            data["detail"] = self.detail
        return data

    @classmethod
    def from_payload(cls, payload: ImagePayload) -> ImageBlock:
        """Construct an ``ImageBlock`` from a validated ``ImagePayload``."""
        return cls(
            mime_type=payload.mime_type,
            data_base64=payload.data_base64,
            size_bytes=payload.size_bytes,
            label=payload.label,
            detail=payload.detail,
        )

    @classmethod
    def from_data_uri(
        cls,
        url: str,
        *,
        label: str | None = None,
        detail: ImageDetail = "auto",
        max_bytes: int | None = DEFAULT_MAX_IMAGE_BYTES,
    ) -> ImageBlock:
        """Validate a base64 image data URI and construct an ``ImageBlock``."""
        mime, normalized_b64, size_bytes = validate_image_data_uri(url, max_bytes=max_bytes)
        return cls(
            mime_type=mime,
            data_base64=normalized_b64,
            size_bytes=size_bytes,
            label=label,
            detail=detail,
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        max_bytes: int | None = None,
    ) -> ImageBlock:
        """Deserialize and validate an image block from a dictionary."""
        mime_type = data.get("mime_type")
        data_base64 = data.get("data_base64")
        if not isinstance(mime_type, str) or not isinstance(data_base64, str):
            raise ImageValidationError("Image block requires string 'mime_type' and 'data_base64'.")
        raw_detail = data.get("detail", "auto")
        if not isinstance(raw_detail, str) or raw_detail not in VALID_IMAGE_DETAILS:
            raise ImageValidationError(f"Invalid image detail: {raw_detail!r}")
        raw_label = data.get("label")
        label = raw_label if isinstance(raw_label, str) else None
        uri = build_image_data_uri(mime_type.strip().lower(), data_base64)
        return cls.from_data_uri(
            uri,
            label=label,
            detail=raw_detail,  # type: ignore[arg-type]
            max_bytes=max_bytes,
        )


ContentBlock = TextBlock | ImageBlock


def content_block_from_dict(
    data: Mapping[str, Any],
    *,
    max_bytes: int | None = None,
) -> ContentBlock:
    """Deserialize a canonical content block dict into ``TextBlock`` or ``ImageBlock``."""
    block_type = data.get("type")
    if block_type == "text":
        return TextBlock.from_dict(data)
    if block_type == "image":
        return ImageBlock.from_dict(data, max_bytes=max_bytes)
    raise ValueError(f"Invalid content block type: {block_type!r}")
