from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

from the_harness.utils.text import (
    MandatoryArgMissingError,
    StringRequiredError,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from openai.types.chat import ChatCompletionToolUnionParam

    from the_harness.tools.protocol import Tool, ToolContext

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


class ToolRegistry:
    """Registry storing tools, exporting OpenAI schemas, and dispatching calls."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def register(self, tool: Tool) -> None:
        """Register a tool under its name.

        Raises:
            ValueError: If another tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        """Remove ``name`` from the registry, returning ``True`` if it was present."""
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> Tool | None:
        """Return the registered tool with ``name``, or ``None`` if absent."""
        return self._tools.get(name)

    def filter(self, allowed_names: Iterable[str]) -> ToolRegistry:
        """Return a new registry exposing only registered tools in ``allowed_names``."""
        allowed = set(allowed_names)
        return ToolRegistry(tool for tool in self._tools.values() if tool.name in allowed)

    def catalog(self) -> list[ChatCompletionToolUnionParam]:
        """Export registered tools as OpenAI ``ChatCompletionToolUnionParam`` dicts."""
        return [
            cast(
                "ChatCompletionToolUnionParam",
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                },
            )
            for tool in self._tools.values()
        ]

    def prepare_call(
        self, name: str, raw_arguments: str
    ) -> tuple[Tool | None, dict[str, Any] | None, str | None]:
        """Look up a tool, parse JSON arguments, and validate against its schema."""
        tool = self._tools.get(name)
        if tool is None:
            return None, None, f"Error: unknown tool '{name}'"

        args, error = _parse_arguments(name, raw_arguments)
        if error is not None:
            return None, None, error
        assert args is not None

        validation_error = _validate_arguments(tool.parameters, args)
        if validation_error is not None:
            return None, None, validation_error
        return tool, args, None

    async def execute_prepared(self, tool: Tool, args: dict[str, Any], ctx: ToolContext) -> str:
        """Execute a validated tool with parsed arguments and runtime context."""
        try:
            return await tool.execute(args, ctx)
        except (StringRequiredError, MandatoryArgMissingError) as e:
            return f"{e}"

    async def dispatch(self, name: str, raw_arguments: str, ctx: ToolContext) -> str:
        """Parse and validate JSON arguments, then execute the named tool."""
        tool, args, error = self.prepare_call(name, raw_arguments)
        if error is not None:
            return error
        assert tool is not None and args is not None
        return await self.execute_prepared(tool, args, ctx)


def _parse_arguments(name: str, raw_arguments: str) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw_arguments, str):
        return None, f"Error: arguments for tool '{name}' must be a JSON string"
    try:
        args = json.loads(raw_arguments)
    except json.JSONDecodeError as e:
        return None, f"Error: invalid JSON arguments for tool '{name}': {e}"
    if not isinstance(args, dict):
        return (
            None,
            f"Error: expected JSON object arguments for tool '{name}', got {type(args).__name__}",
        )
    return args, None


def _validate_arguments(schema: dict[str, Any], args: dict[str, Any]) -> str | None:
    required = schema.get("required") or ()
    for key in required:
        if key not in args or args[key] is None:
            return f"Error: argument {key} is not found"

    properties = schema.get("properties") or {}
    for key, spec in properties.items():
        if key not in args or args[key] is None or not isinstance(spec, dict):
            continue
        value = args[key]
        expected_type = spec.get("type")
        if expected_type and not _matches_json_type(value, expected_type):
            return f"Error: {key} must be a {expected_type}"
        enum_values = spec.get("enum")
        if enum_values is not None and value not in enum_values:
            return f"Error: {key} must be one of {enum_values}"
    return None


def _matches_json_type(value: Any, expected_type: str | list[str]) -> bool:
    if isinstance(expected_type, list):
        return any(_matches_single_json_type(value, item) for item in expected_type)
    return _matches_single_json_type(value, expected_type)


def _matches_single_json_type(value: Any, expected_type: Any) -> bool:
    if not isinstance(expected_type, str):
        return True
    if expected_type == "null":
        return value is None
    py_types = _JSON_TYPES.get(expected_type)
    if py_types is None:
        return True
    if expected_type in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, py_types)
