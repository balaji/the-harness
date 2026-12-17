import json as JSON
import os
import sys
from typing import Any, cast

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
)

from the_harness.skills.parser import identified_claude_skills
from the_harness.tools import TOOLS_CATALOG
from the_harness.tools.bash import exec as bash_tool
from the_harness.tools.read import exec as read_tool
from the_harness.tools.write import exec as write_tool

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")
MODEL = os.getenv("OPENROUTER_MODEL", default="anthropic/claude-haiku-4.5")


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
    try:
        args = JSON.loads(raw_arguments)
    except JSON.JSONDecodeError as e:
        return f"Error: invalid JSON arguments for tool '{name}': {e}"

    if not isinstance(args, dict):
        return f"Error: expected JSON object arguments for tool '{name}', got {type(args).__name__}"

    match name:
        case "Read":
            return read_tool(args.get("file_path"))
        case "Write":
            return write_tool(args.get("file_path"), args.get("content"))
        case "Bash":
            return bash_tool(args.get("command"))
        case _:
            return f"Error: unknown tool '{name}'"


def _initialize_messages(content: str) -> list[ChatCompletionMessageParam]:
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": content}]
    skills = identified_claude_skills()
    if skills:
        skills_str = "\n".join([f"- {s.name}: {s.description}" for s in skills])
        messages.append(
            {
                "role": "system",
                "content": f"You have access to the following skills:\n\n#{skills_str}",
            }
        )
    return messages


def the_loop(args, max_turns: int = 30) -> str | None:
    if not API_KEY:
        raise RuntimeError("MODEL_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = _initialize_messages(args.p)
    for _ in range(max_turns):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS_CATALOG,
        )

        if not response.choices:
            raise RuntimeError("no choices in response")

        first_choice = response.choices[0]
        msg = first_choice.message
        if first_choice.finish_reason == "stop" or not msg.tool_calls:
            if msg.content:
                print(msg.content)
            return msg.content

        messages.append(_to_message_param(msg))

        for tool_call in msg.tool_calls:
            if tool_call.type == "function":
                result = _execute_tool(tool_call.function.name, tool_call.function.arguments)
            else:
                result = f"Error: unsupported tool call type '{tool_call.type}'"

            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})

    print(f"Reached max turns ({max_turns}) without completion.", file=sys.stderr)
    return None
