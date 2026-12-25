import json as JSON
import os
import sys
from typing import Any, cast

from dotenv import load_dotenv
from openai import APIError, OpenAI
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
)

from the_harness.lsp.lsp_client import LSPClient
from the_harness.prompt.parser import slash_commands_in_prompt
from the_harness.skills.skill import Skill
from the_harness.tools import TOOLS_CATALOG
from the_harness.tools.bash import exec as bash_tool
from the_harness.tools.lsp import LSPTool
from the_harness.tools.lsp import exec as lsp_tool
from the_harness.tools.read import exec as read_tool
from the_harness.tools.skill import exec as skill_tool
from the_harness.tools.write import exec as write_tool
from the_harness.utils.skill_utils import identified_claude_skills
from the_harness.utils.string_utils import (
    StringRequiredException,
    optional_str,
    require_str,
    truncate_output,
)

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")
MODEL = os.getenv("OPENROUTER_MODEL", default="anthropic/claude-haiku-4.5")
REQUEST_TIMEOUT_SECONDS = 120
SUBAGENT_SYSTEM_PROMPT = (
    "You are a subagent running a task on behalf of a parent agent. Complete the task "
    "using the available tools. Your final message is returned verbatim to the parent "
    "agent as the result, so end with a concise, self-contained answer."
)

LSP_TOOL: LSPTool | None = None
try:
    _lsp_client = LSPClient.from_environment()
    if _lsp_client is not None:
        LSP_TOOL = LSPTool(_lsp_client)
        print("LSP client connected", file=sys.stderr)
except Exception as e:
    print(f"Error initializing LSP client: {e}", file=sys.stderr)


def the_loop(args, max_turns: int = 30) -> str | None:
    """Run the chat completion loop, executing requested tool calls until completion.

    Args:
        args: Parsed CLI namespace containing the user prompt in ``args.p``.
        max_turns: Maximum number of model round-trips before giving up.

    Returns:
        The final assistant message content, or ``None`` if the loop ends due to
        an API error, missing choices, or reaching ``max_turns``.

    Raises:
        RuntimeError: If ``OPENROUTER_API_KEY`` is not set.
    """
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    content = run_agent(_initialize_messages(args.p), max_turns=max_turns)
    if content:
        print(content)
    return content


def run_agent(messages: list[ChatCompletionMessageParam], max_turns: int = 30) -> str | None:
    """Run the agent loop over ``messages`` until the model stops requesting tools.

    This is used both for the main conversation and for forked skill subagents, each
    of which owns its own independent ``messages`` list. The list is mutated in place
    as assistant and tool messages are appended.

    Args:
        messages: The conversation history to start the loop from.
        max_turns: Maximum number of model round-trips before giving up.

    Returns:
        The final assistant message content, or ``None`` if the loop ends due to
        an API error, missing choices, or reaching ``max_turns``.

    Raises:
        RuntimeError: If ``OPENROUTER_API_KEY`` is not set.
    """
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=REQUEST_TIMEOUT_SECONDS)
    for _ in range(max_turns):
        _attach_new_diagnostics(messages)
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS_CATALOG,
            )
        except APIError as e:
            print(f"Error calling model: {e}", file=sys.stderr)
            return None

        if not response.choices:
            print("Error: no choices in response", file=sys.stderr)
            return None

        first_choice = response.choices[0]
        msg = first_choice.message
        if first_choice.finish_reason == "stop" or not msg.tool_calls:
            return msg.content

        messages.append(_to_message_param(msg))

        for tool_call in msg.tool_calls:
            if tool_call.type == "function":
                name = tool_call.function.name
                raw_arguments = tool_call.function.arguments
                if isinstance(raw_arguments, str):
                    print(f"[tool] {name} {truncate_output(raw_arguments)}", file=sys.stderr)
                    result = _execute_tool(name, raw_arguments)
                else:
                    print(f"[tool] {name} (invalid arguments)", file=sys.stderr)
                    result = f"Error: arguments for tool '{name}' must be a JSON string"
            else:
                print(f"[tool] unsupported type {tool_call.type}", file=sys.stderr)
                result = f"Error: unsupported tool call type '{tool_call.type}'"

            print(result, file=sys.stderr)
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})

    print(f"Reached max turns ({max_turns}) without completion.", file=sys.stderr)
    return None


def subagent_messages(body: str) -> list[ChatCompletionMessageParam]:
    """Build the initial, isolated conversation for a forked skill subagent.

    Args:
        body: The rendered skill body, used as the sole user message.

    Returns:
        System messages describing the subagent's role and available skills,
        followed by ``body`` as a user message.
    """
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SUBAGENT_SYSTEM_PROMPT}
    ]
    messages.extend(_skills_system_messages(identified_claude_skills()))
    messages.append({"role": "user", "content": body})
    return messages


def _attach_new_diagnostics(messages: list[ChatCompletionMessageParam]) -> None:
    if LSP_TOOL is None:
        return

    latest_tool_message = next(
        (m for m in reversed(messages) if m.get("role") == "tool"),
        None,
    )
    if latest_tool_message is None:
        return

    diagnostics = LSP_TOOL.poll_diagnostics()
    if not diagnostics:
        return

    content = latest_tool_message.get("content")
    if isinstance(content, str):
        cast(dict[str, Any], latest_tool_message)["content"] = f"{content}\n\n{diagnostics}"


def _to_message_param(msg: ChatCompletionMessage) -> ChatCompletionMessageParam:
    param: dict[str, Any] = {
        "role": "assistant",
        "content": msg.content,
    }
    if msg.tool_calls:
        param["tool_calls"] = [
            tc.model_dump(exclude_none=True)
            for tc in msg.tool_calls
            if isinstance(tc, ChatCompletionMessageFunctionToolCall)
        ]
    if msg.refusal:
        param["refusal"] = msg.refusal
    if msg.model_extra:
        param.update(msg.model_extra)
    return cast(ChatCompletionMessageParam, param)


def _execute_tool(name: str, raw_arguments: str) -> str:
    if not isinstance(raw_arguments, str):
        return f"Error: arguments for tool '{name}' must be a JSON string"

    try:
        args = JSON.loads(raw_arguments)
    except JSON.JSONDecodeError as e:
        return f"Error: invalid JSON arguments for tool '{name}': {e}"

    if not isinstance(args, dict):
        return f"Error: expected JSON object arguments for tool '{name}', got {type(args).__name__}"

    try:
        match name:
            case "Read":
                return read_tool(require_str(args, "file_path"))
            case "Write":
                return write_tool(
                    LSP_TOOL, require_str(args, "file_path"), require_str(args, "content")
                )
            case "Bash":
                return bash_tool(require_str(args, "command"))
            case "Skill":
                return skill_tool(require_str(args, "name"), optional_str(args, "args"))
            case "LSP":
                return lsp_tool(
                    LSP_TOOL,
                    require_str(args, "operation"),
                    require_str(args, "filePath"),
                    int(args.get("line") or 0),
                    int(args.get("character") or 0),
                )
            case _:
                return f"Error: unknown tool '{name}'"
    except StringRequiredException as e:
        return f"{e}"


def _skills_system_messages(skills: dict[str, Skill]) -> list[ChatCompletionMessageParam]:
    if not skills:
        return []
    skills_str = "\n".join([f"- {s.name}: {s.description}" for s in skills.values()])
    return [
        {
            "role": "system",
            "content": f"You have access to the following skills:\n\n{skills_str}\n\nIf a skill matches the user's request, call the Skill tool with its name and follow the instructions it returns.",
        }
    ]


def _initialize_messages(content: str) -> list[ChatCompletionMessageParam]:
    user_messages: list[ChatCompletionMessageParam] = []
    skills = identified_claude_skills()
    system_messages = _skills_system_messages(skills)
    if skills:
        slash_commands = slash_commands_in_prompt(content, skills)
        skill_details = [skills[cmd].skill_details(args) for cmd, args in slash_commands.items()]
        if skill_details:
            user_messages.append({"role": "user", "content": "\n".join(skill_details)})

    user_messages.append({"role": "user", "content": content})
    return system_messages + user_messages
