from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from the_harness.tools.user_input import (
    UserInputOption,
    UserInputQuestion,
    UserInputRequest,
    UserInputResponse,
)

if TYPE_CHECKING:
    from the_harness.tools.protocol import RiskTier, ToolContext

NO_HANDLER_ERROR = (
    "Error: Cannot ask interactive questions in non-interactive mode "
    "(no user input handler is attached)."
)


class AskQuestionTool:
    """Built-in tool that collects structured choices or free-text answers from the user."""

    name = "AskQuestion"
    description = (
        "Ask the user one or more structured questions with selectable options or free-text input. "
        "Use when requirements are genuinely ambiguous and you need user input before proceeding."
    )
    risk_tier: RiskTier = "read_only"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "description": "One or more structured questions to present to the user.",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "Question text shown to the user.",
                        },
                        "options": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Selectable choices. Omit or leave empty for free-text input."
                            ),
                        },
                        "is_multi_select": {
                            "type": "boolean",
                            "description": "Allow selecting multiple options when true.",
                        },
                    },
                    "required": ["question"],
                },
            }
        },
        "required": ["questions"],
    }

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Present ``args['questions']`` via ``ctx.user_input_callback`` and format answers."""
        callback = ctx.user_input_callback
        if callback is None:
            return NO_HANDLER_ERROR
        parsed = _parse_questions(args.get("questions"))
        if isinstance(parsed, str):
            return parsed
        request = UserInputRequest(request_id="ask-question", questions=parsed)
        response = await callback(request)
        return _format_response(parsed, response)


def _parse_questions(raw_questions: Any) -> tuple[UserInputQuestion, ...] | str:
    if not isinstance(raw_questions, list) or not raw_questions:
        return "Error: AskQuestion requires a non-empty 'questions' array."
    questions: list[UserInputQuestion] = []
    for idx, entry in enumerate(raw_questions, start=1):
        parsed = _parse_single_question(idx, entry)
        if isinstance(parsed, str):
            return parsed
        questions.append(parsed)
    return tuple(questions)


def _parse_single_question(idx: int, entry: Any) -> UserInputQuestion | str:
    if not isinstance(entry, dict):
        return f"Error: AskQuestion question #{idx} must be an object."
    raw_prompt = entry.get("question")
    if not isinstance(raw_prompt, str) or not raw_prompt.strip():
        return f"Error: AskQuestion question #{idx} requires a non-empty 'question' string."
    raw_options = entry.get("options")
    options = _parse_options(raw_options)
    if isinstance(options, str):
        return f"Error: AskQuestion question #{idx} {options}"
    multi = entry.get("is_multi_select", False)
    if not isinstance(multi, bool):
        return f"Error: AskQuestion question #{idx} 'is_multi_select' must be a boolean."
    if multi and not options:
        return f"Error: AskQuestion question #{idx} with is_multi_select=true requires 'options'."
    key = f"q{idx}"
    return UserInputQuestion(
        key=key,
        prompt=raw_prompt.strip(),
        options=options,
        multi_select=multi,
        allow_other=True,
        other_key=f"{key}_other" if options else None,
    )


def _parse_options(raw_options: Any) -> tuple[UserInputOption, ...] | str:
    if raw_options is None:
        return ()
    if not isinstance(raw_options, list):
        return "'options' must be an array of strings."
    parsed: list[UserInputOption] = []
    for opt_idx, raw_opt in enumerate(raw_options, start=1):
        if not isinstance(raw_opt, str) or not raw_opt.strip():
            return "'options' entries must be non-empty strings."
        label = raw_opt.strip()
        parsed.append(UserInputOption(value=str(opt_idx), label=label))
    return tuple(parsed)


def _format_response(
    questions: tuple[UserInputQuestion, ...],
    response: UserInputResponse,
) -> str:
    if response.action == "cancel":
        return "User cancelled the question prompt."
    if response.action == "decline":
        return "User declined to answer the question prompt."
    lines = ["User answers:"]
    for question in questions:
        formatted = _format_question_answer(question, response.answers)
        lines.append(f"- {question.prompt}: {formatted}")
    return "\n".join(lines)


def _format_question_answer(
    question: UserInputQuestion,
    answers: dict[str, str | tuple[str, ...]],
) -> str:
    label_map = {opt.value: opt.label for opt in question.options}
    raw_value = answers.get(question.key)
    raw_other = answers.get(question.other_key) if question.other_key else None
    other_text = raw_other.strip() if isinstance(raw_other, str) else ""

    parts: list[str] = []
    if isinstance(raw_value, tuple):
        selected = [label_map.get(item, item) for item in raw_value if item]
        if selected:
            parts.append(", ".join(selected))
    elif isinstance(raw_value, str) and raw_value.strip():
        parts.append(label_map.get(raw_value, raw_value.strip()))

    if other_text:
        parts.append(f"Other: {other_text}" if parts else other_text)
    return "; ".join(parts) if parts else "(no answer)"
