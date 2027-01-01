from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, cast

from the_harness.prompt import format_skills_section, resolve_prompt_mentions
from the_harness.prompt.parser import slash_commands_in_prompt
from the_harness.session import Session, session_from_raw_messages

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from openai.types.chat import ChatCompletionMessageParam

    from the_harness.config import Config
    from the_harness.skills.skill import AsyncSubagentRunner, Skill
    from the_harness.tools import ToolRegistry

logger = logging.getLogger(__name__)


def build_user_message_param(
    text: str,
    images: tuple[Any, ...],
) -> ChatCompletionMessageParam:
    """Build an OpenAI-compatible user message param with optional image parts."""
    if not images:
        return {"role": "user", "content": text}
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for image in images:
        image_url: dict[str, Any] = {"url": image.data_uri}
        if image.detail != "auto":
            image_url["detail"] = image.detail
        parts.append({"type": "image_url", "image_url": image_url})
    return cast("ChatCompletionMessageParam", {"role": "user", "content": parts})


def filter_tool_registry(
    registry: ToolRegistry,
    allowed_tools: tuple[str, ...] | None,
) -> ToolRegistry:
    """Filter ``registry`` to ``allowed_tools``, logging and ignoring unknown names."""
    if allowed_tools is None:
        return registry
    unknown = [name for name in allowed_tools if name not in registry]
    if unknown:
        logger.warning("Ignoring unknown allowed-tools entries: %s", ", ".join(unknown))
    return registry.filter(allowed_tools)


def prompt_skill_registry(
    prompt: str,
    skills: Mapping[str, Skill],
    base_registry: ToolRegistry,
) -> ToolRegistry:
    """Restrict ``base_registry`` by intersecting ``allowed_tools`` of inline slash skills."""
    if not skills:
        return base_registry
    slash_commands = slash_commands_in_prompt(prompt, skills)
    if not slash_commands:
        return base_registry
    restricted: tuple[str, ...] | None = None
    for cmd in slash_commands:
        skill = skills[cmd]
        if skill.is_forked() or skill.allowed_tools is None:
            continue
        if restricted is None:
            restricted = skill.allowed_tools
        else:
            allowed_set = set(skill.allowed_tools)
            restricted = tuple(name for name in restricted if name in allowed_set)
    return filter_tool_registry(base_registry, restricted)


def skills_system_messages(skills: dict[str, Skill]) -> list[ChatCompletionMessageParam]:
    """Format discovered skills as a system message list, or empty if none exist."""
    section = format_skills_section(skills)
    if not section:
        return []
    return [{"role": "system", "content": section}]


def load_skills(
    explicit_workspace_root: Path | None,
    *,
    skills_loader: Callable[..., dict[str, Skill]],
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
    extra_dirs: tuple[Path, ...] = (),
) -> dict[str, Skill]:
    """Load discovered skills using default or explicit workspace/user-global options."""
    if (
        explicit_workspace_root is None
        and user_config_dir is None
        and include_user_global
        and not extra_dirs
    ):
        return skills_loader()
    return skills_loader(
        workspace_root=explicit_workspace_root,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
        extra_dirs=extra_dirs,
    )


def build_system_messages(  # noqa: PLR0913
    *,
    workspace_root: Path,
    registry: ToolRegistry,
    skills: dict[str, Skill],
    system_prompt: str | None,
    system_prompt_builder: Callable[..., Any],
    user_config_dir: Path | None,
    include_user_global: bool,
    extra_files: tuple[Path, ...] = (),
) -> list[ChatCompletionMessageParam]:
    """Assemble leading system messages from an override or the workspace prompt builder."""
    if system_prompt is not None:
        return [{"role": "system", "content": system_prompt}, *skills_system_messages(skills)]
    assembled = system_prompt_builder(
        workspace_root=workspace_root,
        registry=registry,
        skills=skills,
        user_config_dir=user_config_dir,
        include_user_global=include_user_global,
        extra_files=extra_files,
    )
    return [{"role": "system", "content": assembled.render()}]


def build_subagent_messages(
    body: str,
    *,
    subagent_system_prompt: str,
    skills: dict[str, Skill],
) -> list[ChatCompletionMessageParam]:
    """Build the initial, isolated conversation for a forked skill subagent."""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": subagent_system_prompt}
    ]
    messages.extend(skills_system_messages(skills))
    messages.append({"role": "user", "content": body})
    return messages


async def build_initial_messages(  # noqa: PLR0913
    content: str,
    *,
    workspace_root: Path,
    max_image_bytes: int,
    system_messages: list[ChatCompletionMessageParam],
    skills: dict[str, Skill],
    subagent_runner: AsyncSubagentRunner | None = None,
) -> list[ChatCompletionMessageParam]:
    """Resolve ``@file`` mentions and slash-command skills into initial chat messages."""
    resolution = await asyncio.to_thread(
        resolve_prompt_mentions,
        content,
        workspace_root,
        max_image_bytes=max_image_bytes,
    )
    user_text = resolution.content
    if skills:
        slash_commands = slash_commands_in_prompt(content, skills)
        if slash_commands:
            skill_details = [
                await skills[cmd].resolve(args, subagent_runner=subagent_runner)
                for cmd, args in slash_commands.items()
            ]
            user_text = resolution.apply_to("\n".join(skill_details))

    user_message = build_user_message_param(user_text, resolution.images)
    return [*system_messages, user_message]


def create_harness_session(  # noqa: PLR0913
    config: Config,
    *,
    workspace_root: Path,
    load_skills_fn: Callable[..., dict[str, Skill]],
    system_messages_fn: Callable[..., list[ChatCompletionMessageParam]],
    persist_session: Callable[[Session], None],
    system_prompt: str | None = None,
    user_config_dir: Path | None = None,
    include_user_global: bool = True,
) -> Session:
    """Create and persist a new CLI or OpenAI-compatible session for ``config``.

    MCP servers are deliberately not connected here: ``tools/list`` round-trips
    to remote servers can take seconds, so they are deferred to first turn use.
    """
    if config.is_cli_backend:
        session = Session(
            workspace_root=workspace_root,
            backend_transport=config.transport,
            backend_provider=config.provider,
        )
        persist_session(session)
        return session
    skills = load_skills_fn(user_config_dir, include_user_global=include_user_global)
    system_messages = system_messages_fn(
        skills, system_prompt, user_config_dir, include_user_global=include_user_global
    )
    session = session_from_raw_messages(system_messages, workspace_root)
    persist_session(session)
    return session
