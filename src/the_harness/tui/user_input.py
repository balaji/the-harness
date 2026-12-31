from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from textual.containers import Horizontal, Vertical, VerticalGroup
from textual.widgets import Input, Static

from the_harness.runtime import UserInputAnswerValue, UserInputQuestion, UserInputResponse
from the_harness.tui.styles import USER_INPUT_PROMPT_CSS

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult

    from the_harness.runtime import UserInputRequest

SELECTED_PREFIX = ">"
UNSELECTED_PREFIX = " "
GENERIC_MESSAGES = frozenset({"the agent has a question.", "the agent has questions."})


@dataclass
class _QuestionDraft:
    selected_single: str | None = None
    selected_multi: list[str] = field(default_factory=list)
    other_text: str = ""
    cursor_index: int = 0


class UserInputPrompt(VerticalGroup):
    """Inline interactive prompt collecting single-select, multi-select, or text answers."""

    DEFAULT_CSS = USER_INPUT_PROMPT_CSS
    can_focus: ClassVar[bool] = True

    def __init__(self, request: UserInputRequest) -> None:
        self._request = request
        self._future: asyncio.Future[UserInputResponse] = asyncio.get_running_loop().create_future()
        self._question_index = 0
        self._drafts = [_QuestionDraft() for _ in request.questions]
        super().__init__(classes="user-input-prompt")

    def compose(self) -> ComposeResult:
        """Render header, optional message, question panels, and navigation hints."""
        yield Static(self._format_header(), id="user-input-header", markup=False)
        if self._request.message and self._request.message.lower() not in GENERIC_MESSAGES:
            yield Static(self._request.message, classes="user-input-message", markup=False)
        for q_idx, question in enumerate(self._request.questions):
            panel_classes = "user-input-panel" if q_idx == 0 else "user-input-panel hidden"
            with Vertical(id=f"ui-panel-{q_idx}", classes=panel_classes):
                yield from self._compose_question(q_idx, question)
        yield Static(self._format_hint(), id="user-input-hint", markup=False)

    def on_mount(self) -> None:
        """Highlight the first option and scroll the prompt into view."""
        self._sync_question_visibility()
        self._sync_active_question(focus_target=True)
        self.scroll_visible(animate=False)

    def on_key(self, event: events.Key) -> None:
        """Handle navigation, toggling, stepping, and submission keys."""
        if not self._request.questions:
            return
        question = self._current_question
        input_widget = self._current_other_input()
        in_input = input_widget is not None and input_widget.has_focus
        key = event.key
        can_step = len(self._request.questions) > 1 and (
            not in_input or (input_widget is not None and not input_widget.value)
        )
        if key == "up" or (key == "k" and not in_input):
            event.stop()
            event.prevent_default()
            self._move_cursor(-1)
        elif key == "down" or (key == "j" and not in_input):
            event.stop()
            event.prevent_default()
            self._move_cursor(1)
        elif key == "left" and can_step:
            event.stop()
            event.prevent_default()
            self._step_question(-1)
        elif key == "right" and can_step:
            event.stop()
            event.prevent_default()
            self._step_question(1)
        elif key == "space" and not in_input:
            event.stop()
            event.prevent_default()
            self._handle_space(question)
        elif key == "enter" and not in_input:
            event.stop()
            event.prevent_default()
            self._handle_enter(question)
        elif key.isdigit() and not in_input:
            self._handle_digit(event, question)

    def on_click(self, event: events.Click) -> None:
        """Handle mouse clicks on option rows and free-text input rows."""
        widget = event.widget
        if widget is None or not widget.id:
            return
        parsed = _parse_widget_id(widget.id)
        if parsed is None:
            return
        kind, q_idx, opt_idx = parsed
        if q_idx != self._question_index:
            return
        event.stop()
        question = self._current_question
        draft = self._current_draft
        if kind == "other":
            draft.cursor_index = len(question.options)
            self._sync_active_question(focus_target=True)
            return
        draft.cursor_index = opt_idx
        if question.multi_select:
            self._toggle_multi(question, draft, opt_idx)
            self._sync_active_question(focus_target=False)
        else:
            self._choose_single_and_advance(question, draft, opt_idx)

    def on_input_focus(self, event: events.Focus) -> None:
        """Keep highlight synchronized when the free-text Other input gains focus."""
        sender_id = event.sender.id or ""
        parsed = _parse_widget_id(sender_id)
        if parsed is not None and parsed[0] == "other" and parsed[1] == self._question_index:
            self._current_draft.cursor_index = len(self._current_question.options)
            self._sync_active_question(focus_target=False)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Store free-form input and advance to the next question or submit."""
        event.stop()
        question = self._current_question
        draft = self._current_draft
        text = event.value.strip()
        draft.other_text = text
        if text and not question.multi_select:
            draft.selected_single = None
        self._advance_or_submit()

    def cancel(self) -> None:
        """Resolve the prompt as cancelled during dismissal, interruption, or shutdown."""
        self._resolve(UserInputResponse.cancel())

    @property
    def request(self) -> UserInputRequest:
        """Return the ``UserInputRequest`` rendered by this prompt."""
        return self._request

    @property
    def question_index(self) -> int:
        """Return the 0-based index of the currently displayed question."""
        return self._question_index

    async def wait_for_response(self) -> UserInputResponse:
        """Await the user's structured response or cancellation."""
        return await self._future

    @property
    def _current_question(self) -> UserInputQuestion:
        return self._request.questions[self._question_index]

    @property
    def _current_draft(self) -> _QuestionDraft:
        return self._drafts[self._question_index]

    def _compose_question(self, q_idx: int, question: UserInputQuestion) -> ComposeResult:
        prompt_text = question.prompt
        if question.multi_select:
            prompt_text = f"{prompt_text} (select one or more)"
        yield Static(prompt_text, classes="user-input-question", markup=False)
        with Vertical(classes="user-input-options"):
            for opt_idx in range(len(question.options)):
                yield Static(
                    self._format_option_line(question, self._drafts[q_idx], opt_idx),
                    id=f"ui-opt-{q_idx}-{opt_idx}",
                    classes="user-input-option",
                    markup=False,
                )
            if question.allow_other or not question.options:
                row_id = f"ui-other-row-{q_idx}"
                prefix_id = f"ui-other-prefix-{q_idx}"
                input_id = f"ui-other-input-{q_idx}"
                with Horizontal(id=row_id, classes="user-input-option user-input-other-row"):
                    yield Static(
                        self._format_other_prefix(question, self._drafts[q_idx]),
                        id=prefix_id,
                        classes="user-input-other-prefix",
                        markup=False,
                    )
                    yield Input(
                        placeholder=question.other_placeholder,
                        id=input_id,
                        classes="user-input-other-input",
                    )

    def _row_count(self, question: UserInputQuestion) -> int:
        has_other = question.allow_other or not question.options
        return len(question.options) + (1 if has_other else 0)

    def _is_other_row(self, question: UserInputQuestion, index: int) -> bool:
        return (question.allow_other or not question.options) and index == len(question.options)

    def _current_other_input(self) -> Input | None:
        question = self._current_question
        if not (question.allow_other or not question.options):
            return None
        return self.query_one(f"#ui-other-input-{self._question_index}", Input)

    def _save_other_text(self) -> None:
        input_widget = self._current_other_input()
        if input_widget is not None:
            self._current_draft.other_text = input_widget.value.strip()

    def _move_cursor(self, delta: int) -> None:
        question = self._current_question
        count = self._row_count(question)
        if count == 0:
            return
        self._save_other_text()
        draft = self._current_draft
        draft.cursor_index = (draft.cursor_index + delta) % count
        self._sync_active_question(focus_target=True)

    def _step_question(self, delta: int) -> None:
        self._save_other_text()
        next_idx = self._question_index + delta
        if not (0 <= next_idx < len(self._request.questions)):
            return
        self._question_index = next_idx
        self._sync_question_visibility()
        self._sync_active_question(focus_target=True)

    def _handle_space(self, question: UserInputQuestion) -> None:
        draft = self._current_draft
        if question.multi_select and not self._is_other_row(question, draft.cursor_index):
            self._toggle_multi(question, draft, draft.cursor_index)
            self._sync_active_question(focus_target=False)

    def _handle_enter(self, question: UserInputQuestion) -> None:
        draft = self._current_draft
        if self._is_other_row(question, draft.cursor_index):
            input_widget = self._current_other_input()
            if input_widget is not None:
                input_widget.focus()
            return
        if question.multi_select:
            self._advance_or_submit()
        else:
            self._choose_single_and_advance(question, draft, draft.cursor_index)

    def _handle_digit(self, event: events.Key, question: UserInputQuestion) -> None:
        index = int(event.key) - 1
        count = self._row_count(question)
        if not (0 <= index < count):
            return
        event.stop()
        event.prevent_default()
        draft = self._current_draft
        draft.cursor_index = index
        if self._is_other_row(question, index):
            self._sync_active_question(focus_target=True)
            return
        if question.multi_select:
            self._toggle_multi(question, draft, index)
            self._sync_active_question(focus_target=False)
        else:
            self._choose_single_and_advance(question, draft, index)

    def _choose_single_and_advance(
        self,
        question: UserInputQuestion,
        draft: _QuestionDraft,
        opt_idx: int,
    ) -> None:
        draft.selected_single = question.options[opt_idx].value
        draft.other_text = ""
        input_widget = self._current_other_input()
        if input_widget is not None:
            input_widget.value = ""
        self._advance_or_submit()

    def _toggle_multi(
        self,
        question: UserInputQuestion,
        draft: _QuestionDraft,
        opt_idx: int,
    ) -> None:
        value = question.options[opt_idx].value
        if value in draft.selected_multi:
            draft.selected_multi.remove(value)
        else:
            option_order = {opt.value: idx for idx, opt in enumerate(question.options)}
            draft.selected_multi.append(value)
            draft.selected_multi.sort(key=lambda item: option_order.get(item, 0))

    def _advance_or_submit(self) -> None:
        self._save_other_text()
        if self._question_index + 1 < len(self._request.questions):
            self._question_index += 1
            self._sync_question_visibility()
            self._sync_active_question(focus_target=True)
            return
        self._resolve(UserInputResponse.accept(self._build_answers()))

    def _build_answers(self) -> dict[str, UserInputAnswerValue]:
        answers: dict[str, UserInputAnswerValue] = {}
        for question, draft in zip(self._request.questions, self._drafts, strict=True):
            other = draft.other_text.strip()
            if question.multi_select:
                if draft.selected_multi:
                    answers[question.key] = tuple(draft.selected_multi)
                if other and question.other_key:
                    answers[question.other_key] = other
            elif question.options:
                if other and question.other_key:
                    answers[question.other_key] = other
                elif draft.selected_single:
                    answers[question.key] = draft.selected_single
            elif other:
                answers[question.key] = other
        return answers

    def _sync_question_visibility(self) -> None:
        self.query_one("#user-input-header", Static).update(self._format_header())
        self.query_one("#user-input-hint", Static).update(self._format_hint())
        for idx in range(len(self._request.questions)):
            panel = self.query_one(f"#ui-panel-{idx}", Vertical)
            panel.set_class(idx != self._question_index, "hidden")

    def _sync_active_question(self, *, focus_target: bool) -> None:
        q_idx = self._question_index
        question = self._current_question
        draft = self._current_draft
        for opt_idx in range(len(question.options)):
            row = self.query_one(f"#ui-opt-{q_idx}-{opt_idx}", Static)
            row.update(self._format_option_line(question, draft, opt_idx))
            row.set_class(opt_idx == draft.cursor_index, "selected")
        if question.allow_other or not question.options:
            is_selected = self._is_other_row(question, draft.cursor_index)
            other_row = self.query_one(f"#ui-other-row-{q_idx}", Horizontal)
            prefix = self.query_one(f"#ui-other-prefix-{q_idx}", Static)
            prefix.update(self._format_other_prefix(question, draft))
            other_row.set_class(is_selected, "selected")
            if focus_target:
                if is_selected:
                    self.query_one(f"#ui-other-input-{q_idx}", Input).focus()
                else:
                    self.focus()
        elif focus_target:
            self.focus()

    def _format_header(self) -> str:
        total = len(self._request.questions)
        if total <= 1:
            return "Question"
        return f"Question {self._question_index + 1} of {total}"

    def _format_hint(self) -> str:
        question = self._current_question
        parts = ["↑/↓ navigate"]
        if question.multi_select:
            parts.append("Space toggle")
            parts.append("Enter next" if self._has_next() else "Enter submit")
        else:
            parts.append("Enter select")
        if len(self._request.questions) > 1:
            parts.append("←/→ step")
        parts.append("Esc cancel")
        return " · ".join(parts)

    def _has_next(self) -> bool:
        return self._question_index + 1 < len(self._request.questions)

    def _format_option_line(
        self,
        question: UserInputQuestion,
        draft: _QuestionDraft,
        opt_idx: int,
    ) -> str:
        opt = question.options[opt_idx]
        prefix = SELECTED_PREFIX if opt_idx == draft.cursor_index else UNSELECTED_PREFIX
        if question.multi_select:
            marker = "[x]" if opt.value in draft.selected_multi else "[ ]"
            return f"{prefix} {opt_idx + 1}. {marker} {opt.label}"
        return f"{prefix} {opt_idx + 1}. {opt.label}"

    def _format_other_prefix(self, question: UserInputQuestion, draft: _QuestionDraft) -> str:
        is_selected = self._is_other_row(question, draft.cursor_index)
        prefix = SELECTED_PREFIX if is_selected else UNSELECTED_PREFIX
        if not question.options:
            return f"{prefix} "
        return f"{prefix} {len(question.options) + 1}. Other: "

    def _resolve(self, response: UserInputResponse) -> None:
        if not self._future.done():
            self._future.set_result(response)


def _parse_widget_id(widget_id: str) -> tuple[str, int, int] | None:
    if widget_id.startswith("ui-opt-"):
        parts = widget_id.split("-")
        if len(parts) == 4 and parts[2].isdigit() and parts[3].isdigit():
            return ("opt", int(parts[2]), int(parts[3]))
    for prefix in ("ui-other-row-", "ui-other-prefix-", "ui-other-input-"):
        if widget_id.startswith(prefix):
            tail = widget_id.removeprefix(prefix)
            if tail.isdigit():
                return ("other", int(tail), 0)
    return None
