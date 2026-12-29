from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import json
from typing import TYPE_CHECKING, Any

from the_harness.mcp import (
    MCPContentItem,
    MCPDiscoveredTool,
    MCPError,
    MCPManager,
    MCPTimeoutError,
    MCPToolCallResult,
)
from the_harness.utils.images import ImageValidationError, load_image_bytes
from the_harness.utils.text import truncate_output

if TYPE_CHECKING:
    from collections.abc import Sequence

    from the_harness.tools.protocol import RiskTier, ToolContext


def normalize_mcp_input_schema(schema: Any) -> dict[str, Any]:
    """Return a deep-copied JSON Schema object guaranteed to declare ``object`` type."""
    normalized = copy.deepcopy(dict(schema)) if isinstance(schema, dict) else {}
    normalized["type"] = "object"
    properties = normalized.get("properties")
    if not isinstance(properties, dict):
        normalized["properties"] = {}
    return normalized


def format_mcp_tool_result(result: MCPToolCallResult, ctx: ToolContext) -> str:
    """Format an ``MCPToolCallResult`` into bounded text and optional image attachments."""
    parts: list[str] = []
    has_text = False
    for item in result.content:
        formatted, is_text = _format_content_item(item, ctx)
        if formatted:
            parts.append(formatted)
        has_text = has_text or is_text
    if result.structured_content is not None and not has_text:
        parts.append(json.dumps(result.structured_content, indent=2, ensure_ascii=False))
    output = truncate_output("\n\n".join(parts))
    if result.is_error:
        if not output:
            return "Error: MCP tool returned an error"
        if not output.startswith("Error:"):
            return f"Error: {output}"
    return output


class MCPTool:
    """Tool adapter exposing a discovered MCP tool through ``ToolRegistry``."""

    def __init__(
        self,
        manager: MCPManager,
        discovered: MCPDiscoveredTool,
        *,
        risk_tier: RiskTier = "execute",
    ) -> None:
        self._manager = manager
        self.server_name = discovered.server_name
        self.remote_tool_name = discovered.tool_name
        self.name = discovered.qualified_name
        prefix = f"[MCP: {discovered.server_name}]"
        raw_desc = discovered.description.strip()
        if not raw_desc:
            self.description = f"{prefix} Remote tool '{discovered.tool_name}'."
        elif raw_desc.startswith(prefix):
            self.description = raw_desc
        else:
            self.description = f"{prefix} {raw_desc}"
        self.parameters = normalize_mcp_input_schema(discovered.input_schema)
        self.risk_tier: RiskTier = risk_tier

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Execute the remote MCP tool off the event loop and format its output."""
        try:
            result = await asyncio.to_thread(
                self._manager.call_tool,
                self.server_name,
                self.remote_tool_name,
                args,
            )
        except MCPTimeoutError as exc:
            return f"Error: MCP tool call timed out ({self.name}): {exc}"
        except MCPError as exc:
            return f"Error: MCP tool '{self.name}' failed: {exc}"
        return format_mcp_tool_result(result, ctx)


def build_mcp_tools(
    manager: MCPManager,
    discovered: Sequence[MCPDiscoveredTool],
) -> list[MCPTool]:
    """Construct ``MCPTool`` wrappers for every discovered MCP tool."""
    return [MCPTool(manager, item) for item in discovered]


def _format_content_item(item: MCPContentItem, ctx: ToolContext) -> tuple[str, bool]:
    if item.type == "text":
        return item.text or "", bool(item.text)
    if item.type == "image":
        return _format_image_item(item, ctx), False
    if item.type == "resource":
        return _format_resource_item(item), bool(item.text)
    if item.type == "resource_link":
        label = item.name or item.uri or "resource"
        uri = item.uri or ""
        return (f"[Resource link: {label} ({uri})]" if uri else f"[Resource link: {label}]"), False
    if item.type == "audio":
        mime = item.mime_type or "unknown"
        return f"[Audio content: {mime}]", False
    return f"[MCP content: {item.type}]", False


def _format_image_item(item: MCPContentItem, ctx: ToolContext) -> str:
    if not ctx.supports_vision:
        mime = item.mime_type or "image"
        return f"[Image omitted: active model does not support vision ({mime})]"
    if not item.data:
        return "[Image omitted: empty image data]"
    try:
        raw = base64.b64decode(item.data, validate=True)
    except (binascii.Error, ValueError) as exc:
        return f"[Image omitted: invalid base64 data ({exc})]"
    try:
        payload = load_image_bytes(
            raw,
            max_bytes=ctx.max_image_bytes,
            label=item.name or "mcp-image",
        )
    except ImageValidationError as exc:
        return f"[Image omitted: {exc}]"
    ctx.result_images.append(payload)
    return payload.format_summary()


def _format_resource_item(item: MCPContentItem) -> str:
    uri = item.uri or "resource"
    if item.text is not None:
        return f"[Resource: {uri}]\n{item.text}"
    if item.data is not None:
        mime = item.mime_type or "application/octet-stream"
        return f"[Binary resource: {uri} ({mime}, {len(item.data)} base64 chars)]"
    return f"[Resource: {uri}]"
