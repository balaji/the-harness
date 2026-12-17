import os
import sys
import json as JSON

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionMessage,
    ChatCompletionToolUnionParam,
    ChatCompletionMessageFunctionToolCall,
)
from typing import Any, List, cast
from dotenv import load_dotenv
from the_harness.tools import read_tool, write_tool, bash

load_dotenv()

API_KEY = os.getenv("MODEL_API_KEY")
BASE_URL = os.getenv("OPENAI_COMPATIBLE_URL", default="https://openrouter.ai/api/v1")
MODEL = os.getenv("LLM_MODEL_ID", default="anthropic/claude-haiku-4.5")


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


def the_loop(args):
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages: List[ChatCompletionMessageParam] = [{"role": "user", "content": args.p}]
    tools: List[ChatCompletionToolUnionParam] = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path to the file to read",
                        }
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "required": ["file_path", "content"],
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path of the file to write to",
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to write to the file",
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {"type": "string", "description": "The command to execute"}
                    },
                },
            },
        },
    ]
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
        )

        if not response.choices or len(response.choices) == 0:
            raise RuntimeError("no choices in response")

        # You can use print statements as follows for debugging, they'll be visible when running tests.
        print("Logs from your program will appear here!", file=sys.stderr)

        first_choice = response.choices[0]
        msg = first_choice.message
        if first_choice.finish_reason == "stop" or not msg.tool_calls or len(msg.tool_calls) == 0:
            print(first_choice.message.content)
            sys.exit(0)

        messages.append(_to_message_param(msg))

        for tool_call in msg.tool_calls:
            if tool_call.type == "function":
                args = JSON.loads(tool_call.function.arguments)
                match tool_call.function.name:
                    case "Read":
                        result = read_tool(args.get("file_path"))
                    case "Write":
                        result = write_tool(args.get("file_path"), args.get("content"))
                    case "Bash":
                        result = bash(args.get("command"))
                    case _:
                        result = None

                messages.append(
                    {"role": "tool", "tool_call_id": tool_call.id, "content": str(result)}
                )
            else:
                print("First tool call is not a Read function call", file=sys.stderr)
