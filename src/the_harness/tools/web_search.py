from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.tools._web_http import WebRequestError, WebTimeoutError
from the_harness.tools._web_search_providers import SearchResult, WebSearchUnavailableError
from the_harness.utils.text import require_str, truncate_output

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext

_MAX_SEARCH_RESULTS = 20
_DISABLED_MESSAGE = (
    "WebSearch is disabled because no search provider is configured. "
    "Configure '[web_search]' in ~/.config/the-harness/config.toml or .harness/config.toml "
    "(supported providers: tavily, brave, serper, searxng, custom), "
    "or set HARNESS_WEB_SEARCH_PROVIDER."
)


class WebSearchTool:
    """Read-only tool delegating web search queries to a configured pluggable provider."""

    name: str = "WebSearch"
    description: str = (
        "Search the web using the configured search provider (tavily, brave, serper, "
        "searxng, or custom) and return titles, URLs, and snippets. Disabled cleanly when "
        "no provider is configured."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query string.",
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_SEARCH_RESULTS,
                "description": f"Maximum number of results to return (1-{_MAX_SEARCH_RESULTS}).",
            },
        },
        "required": ["query"],
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Run ``query`` using ``ctx.web_search_provider`` and return formatted results."""
        query = require_str(args, "query").strip()
        if not query:
            return "Error: query argument must not be empty"
        max_results, err = _parse_max_results(args)
        if err is not None:
            return err
        provider = ctx.web_search_provider
        if provider is None:
            return _DISABLED_MESSAGE
        return await _run_search(provider, query, max_results)


async def _run_search(provider: Any, query: str, max_results: int | None) -> str:
    try:
        results = await provider.search(query, max_results=max_results)
    except WebSearchUnavailableError as exc:
        return f"WebSearch is unavailable: {exc}"
    except WebTimeoutError as exc:
        return f"Error: web search timed out: {exc}"
    except WebRequestError as exc:
        return f"Error: web search failed: {exc}"
    return truncate_output(_format_results(provider.provider_name, query, results))


def _parse_max_results(args: dict[str, Any]) -> tuple[int | None, str | None]:
    raw = args.get("max_results")
    if raw is None:
        return None, None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None, "Error: max_results must be an integer"
    if raw < 1 or raw > _MAX_SEARCH_RESULTS:
        return None, f"Error: max_results must be between 1 and {_MAX_SEARCH_RESULTS}"
    return raw, None


def _format_results(provider_name: str, query: str, results: list[SearchResult]) -> str:
    if not results:
        return f"No search results found for: {query}"
    lines = [f"Search results for '{query}' (provider: {provider_name}):"]
    for idx, item in enumerate(results, start=1):
        lines.append("")
        lines.append(f"{idx}. {item.title}")
        lines.append(f"   URL: {item.url}")
        if item.snippet:
            lines.append(f"   {item.snippet}")
    return "\n".join(lines)
