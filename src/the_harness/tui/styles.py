_SLIM_SCROLLBAR_CSS = """
* {
    scrollbar-size-vertical: 1;
    scrollbar-size-horizontal: 1;
    scrollbar-background: transparent;
    scrollbar-background-hover: transparent;
    scrollbar-background-active: transparent;
}
"""

APP_CSS = (
    _SLIM_SCROLLBAR_CSS
    + """
Screen {
    layout: vertical;
}

#transcript {
    height: 1fr;
    padding: 0 1;
}

#composer {
    height: auto;
    padding: 0 1;
    margin: 0;
}

#slash-autocomplete {
    height: auto;
    max-height: 8;
    margin: 0;
    border: round $primary;
    background: $surface;
}

#slash-autocomplete.hidden {
    display: none;
}

#busy-indicator {
    display: none;
    height: 1;
    color: $warning;
}

#busy-indicator.visible {
    display: block;
}

#queued-bar {
    height: auto;
    max-height: 5;
    overflow-y: auto;
    color: $accent;
    padding: 0 1;
}

#queued-bar.hidden {
    display: none;
}

#attachment-bar {
    height: auto;
    color: $accent;
    padding: 0 1;
}

#attachment-bar.hidden {
    display: none;
}

#prompt-input {
    height: auto;
    min-height: 3;
    max-height: 10;
    border: round $primary;
    border-title-align: left;
    border-title-color: $text-muted;
    border-subtitle-align: left;
    border-subtitle-color: $text-muted;
    background: $surface;
}

#prompt-input:focus {
    border: round $primary;
}

#status-bar {
    height: auto;
    min-height: 1;
    content-align: left middle;
    padding: 0 1;
    background: $panel;
    color: $text-muted;
}

#status-bar .status-bar--mode-auto {
    color: $error;
    text-style: bold;
}

Input > .input--cursor {
    background: ansi_default;
    color: ansi_default;
    text-style: reverse;
}

.message-user {
    height: auto;
    margin: 1 0 0 0;
    padding: 0 1;
    align: right top;
}

.message-user .message-body {
    width: auto;
    max-width: 80%;
    text-align: left;
}

.message-assistant {
    height: auto;
    margin: 1 0 0 0;
    padding: 0;
}

.reasoning-block,
.reasoning-block:ansi {
    margin: 0 0 1 0;
    padding: 0;
    border-top: none;
    background: transparent;
}

.reasoning-block:focus-within {
    background-tint: transparent;
}

.reasoning-block > CollapsibleTitle {
    padding: 0;
    color: $text-muted;
    background: transparent;
    text-style: none;
}

.reasoning-block > CollapsibleTitle:hover {
    color: $text;
    background: transparent;
}

.reasoning-block > CollapsibleTitle:focus {
    color: $text;
    background: transparent;
    text-style: underline;
}

.reasoning-block > Contents {
    padding: 0 0 0 3;
}

.reasoning-body {
    color: $text-muted;
    padding: 0;
}

.transcript-notice {
    margin: 0 1;
    padding: 0 1;
}

.notice-info {
    color: $text-muted;
}

.notice-warning {
    color: $warning;
}

.notice-error {
    color: $error;
}
"""
)

SHELL_COMMAND_CSS = """
ShellCommandView {
    height: auto;
    margin: 1 0 0 0;
    padding: 0 1;
    border-left: thick $accent;
    background: $surface;
}
ShellCommandView.status-ok {
    border-left: thick $success;
}
ShellCommandView.status-error {
    border-left: thick $error;
}
ShellCommandView.status-cancelled {
    border-left: thick $warning;
}
.shell-header {
    height: auto;
    text-style: bold;
    color: $text;
}
.shell-output {
    height: auto;
    padding: 0 0 0 1;
    color: $text-muted;
}
.shell-status {
    height: auto;
    padding: 0 0 0 1;
    color: $text-disabled;
}
"""

TOOL_CARD_CSS = """
ToolCard {
    height: auto;
    margin: 1 0 0 0;
    padding: 0 1;
    border-left: outer $accent;
}
ToolCard.consecutive {
    margin: 0;
}
ToolCard:focus .tool-card-header {
    color: $primary;
    text-style: underline;
}
ToolCard.status-running { border-left: outer $accent; }
ToolCard.status-awaiting-approval { border-left: outer $warning; }
ToolCard.status-awaiting-input { border-left: outer $primary; }
ToolCard.status-success { border-left: outer $success; }
ToolCard.status-error { border-left: outer $error; }
ToolCard.status-timeout { border-left: outer $warning; }
ToolCard.status-denied { border-left: outer $warning; }
.tool-card-header { height: 1; text-wrap: nowrap; text-overflow: ellipsis; }
ToolCard.expandable .tool-card-header:hover { color: $primary; }
.tool-card-body { height: auto; padding: 0 0 0 2; color: $text-muted; }
.tool-card-toggle { height: auto; padding: 0 0 0 2; color: $text-disabled; }
.tool-card-toggle:hover { color: $text; }
.hidden { display: none; }
"""

APPROVAL_PROMPT_CSS = """
ApprovalPrompt {
    height: auto;
    margin: 1 0 0 0;
    padding: 1;
    border: round $warning;
    background: $surface;
}
ApprovalPrompt.sensitive {
    border: round $error;
}
.approval-header {
    height: auto;
    text-style: bold;
    color: $warning;
}
ApprovalPrompt.sensitive .approval-header {
    color: $error;
}
.approval-reason {
    height: auto;
    color: $text;
    margin: 0 0 1 0;
}
.approval-preview-label {
    height: auto;
    text-style: bold;
    color: $text-muted;
}
.approval-preview {
    height: auto;
    max-height: 18;
    overflow-y: auto;
    padding: 0 1;
    margin: 0 0 1 0;
    background: $panel;
}
.approval-preview.preview-redacted {
    color: $error;
    text-style: italic;
}
.approval-preview.preview-note {
    color: $text-muted;
    text-style: italic;
}
.approval-options {
    height: auto;
}
.approval-option {
    height: 1;
    padding: 0 1;
    color: $text;
}
.approval-option.selected {
    background: transparent;
    color: $primary;
    text-style: bold;
}
#approval-feedback-row {
    height: 1;
    layout: horizontal;
}
.approval-feedback-prefix {
    width: auto;
    height: 1;
    color: $text;
}
.approval-option.selected .approval-feedback-prefix {
    text-style: bold;
}
.approval-feedback {
    width: 1fr;
    height: 1;
    border: none;
    padding: 0;
    background: transparent;
}
.approval-feedback:focus {
    border: none;
    background: transparent;
}
.approval-hint {
    height: 1;
    margin: 1 0 0 0;
    color: $text-muted;
}
"""

MODEL_PICKER_CSS = """
ModelPicker {
    height: auto;
    max-height: 18;
    margin: 0 1 0 1;
    padding: 0 1;
    border: round $primary;
    background: $surface;
}
.model-picker-header {
    height: 1;
    text-style: bold;
    color: $text;
}
#model-picker-filter {
    height: 1;
    margin: 0 0 0 0;
    border: none;
    padding: 0;
    background: $panel;
}
#model-picker-filter:focus {
    border: none;
    background: $panel;
}
#model-picker-list {
    height: auto;
    max-height: 12;
    overflow-y: auto;
    border: none;
    background: transparent;
}
.model-picker-hint {
    height: 1;
    color: $text-muted;
}
"""

REASONING_PICKER_CSS = """
ReasoningPicker {
    height: auto;
    max-height: 12;
    margin: 0 1 0 1;
    padding: 0 1;
    border: round $primary;
    background: $surface;
}
#reasoning-picker-list {
    height: auto;
    max-height: 8;
    overflow-y: auto;
    border: none;
    background: transparent;
}
"""

INFO_DIALOG_CSS = """
InfoDialog {
    height: auto;
    max-height: 70%;
    margin: 0 1 0 1;
    padding: 0 1;
    border: round $primary;
    background: $surface;
}
.info-dialog-header {
    height: 1;
    dock: top;
    text-style: bold;
    color: $text;
}
.info-dialog-scroll {
    height: auto;
    max-height: 1fr;
    overflow-y: auto;
    background: transparent;
}
.info-dialog-body {
    height: auto;
    color: $text;
}
.info-dialog-hint {
    height: 1;
    dock: bottom;
    color: $text-muted;
}
.info-dialog-hint:hover {
    color: $text;
}
"""

FULL_SCREEN_INFO_DIALOG_CSS = """
InfoDialog.full-screen {
    overlay: screen;
    width: 100%;
    height: 100%;
    max-height: 100%;
    margin: 0;
    border: none;
    padding: 1 2;
    background: $surface;
}
InfoDialog.full-screen .info-dialog-header {
    height: 1;
    dock: top;
    margin: 0 0 1 0;
    text-style: bold;
    color: $text;
}
InfoDialog.full-screen .info-dialog-scroll {
    height: 1fr;
    max-height: 100%;
}
InfoDialog.full-screen .info-dialog-hint {
    height: 1;
    dock: bottom;
    margin: 1 0 0 0;
    color: $text-muted;
}
InfoDialog.full-screen .info-dialog-hint:hover {
    color: $text;
}
"""

SESSION_PICKER_CSS = """
SessionPicker {
    height: auto;
    max-height: 18;
    margin: 0 1 0 1;
    padding: 0 1;
    border: round $primary;
    background: $surface;
}
.session-picker-header {
    height: 1;
    text-style: bold;
    color: $text;
}
#session-picker-list {
    height: auto;
    max-height: 14;
    overflow-y: auto;
    border: none;
    background: transparent;
}
.session-picker-hint {
    height: 1;
    color: $text-muted;
}
"""

SESSION_PICKER_APP_CSS = (
    _SLIM_SCROLLBAR_CSS
    + """
Screen {
    layout: vertical;
    padding: 1 2;
}
#session-picker-workspace {
    height: 1;
    margin: 0 1 1 1;
    color: $text-muted;
}
"""
)

CONTINUATION_PROMPT_CSS = """
ContinuationPrompt {
    height: auto;
    margin: 1 0 0 0;
    padding: 1;
    border: round $warning;
    background: $surface;
}
.continuation-header { height: auto; text-style: bold; color: $warning; }
.continuation-message { height: auto; color: $text; margin: 0 0 1 0; }
.continuation-options { height: auto; }
.continuation-option { height: 1; padding: 0 1; color: $text; }
.continuation-option.selected { background: transparent; color: $primary; text-style: bold; }
.continuation-hint { height: 1; margin: 1 0 0 0; color: $text-muted; }
"""

USER_INPUT_PROMPT_CSS = """
UserInputPrompt {
    height: auto;
    margin: 1 0 0 0;
    padding: 1;
    border: round $primary;
    background: $surface;
}
#user-input-header {
    height: auto;
    text-style: bold;
    color: $primary;
}
.user-input-message {
    height: auto;
    color: $text-muted;
    margin: 0 0 1 0;
}
.user-input-question {
    height: auto;
    color: $text;
    text-style: bold;
    margin: 0 0 1 0;
}
.user-input-panel.hidden {
    display: none;
}
.user-input-options {
    height: auto;
}
.user-input-option {
    height: 1;
    padding: 0 1;
    color: $text;
}
.user-input-option.selected {
    background: transparent;
    color: $primary;
    text-style: bold;
}
.user-input-other-row {
    height: 1;
    layout: horizontal;
}
.user-input-other-prefix {
    width: auto;
    height: 1;
    color: $text;
}
.user-input-option.selected .user-input-other-prefix {
    text-style: bold;
}
.user-input-other-input {
    width: 1fr;
    height: 1;
    border: none;
    padding: 0;
    background: transparent;
}
.user-input-other-input:focus {
    border: none;
    background: transparent;
}
#user-input-hint {
    height: 1;
    margin: 1 0 0 0;
    color: $text-muted;
}
"""

REWIND_PICKER_CSS = """
RewindPicker {
    height: auto;
    max-height: 18;
    margin: 0 1 0 1;
    padding: 0 1;
    border: round $primary;
    background: $surface;
}
.rewind-picker-header {
    height: 1;
    text-style: bold;
    color: $text;
}
#rewind-picker-list {
    height: auto;
    max-height: 14;
    overflow-y: auto;
    border: none;
    background: transparent;
}
.rewind-picker-hint {
    height: 1;
    color: $text-muted;
}
"""
