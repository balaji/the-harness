APP_CSS = """
Screen {
    layout: vertical;
}

#transcript {
    height: 1fr;
    padding: 0 1;
}

#composer {
    height: auto;
    border-top: solid $accent;
    padding: 0 1;
}

#busy-indicator {
    height: 1;
    color: $warning;
    display: none;
}

#busy-indicator.visible {
    display: block;
}

#prompt-input {
    height: 4;
    border: tall $primary;
}

#status-bar {
    height: auto;
    padding: 0 1;
    background: $panel;
    color: $text-muted;
}

#status-bar.mode-full-auto {
    background: $error-darken-2;
    color: $text;
    text-style: bold;
}

.message-user {
    height: auto;
    margin: 1 0 0 0;
    padding: 0 1;
    border-left: thick $accent;
}

.message-assistant {
    height: auto;
    margin: 1 0 0 0;
    padding: 0 1;
    border-left: thick $success;
}

.message-role {
    text-style: bold;
    color: $text-muted;
}

.reasoning-block {
    margin: 0 0 1 0;
}

.reasoning-body {
    color: $text-muted;
    padding: 0 1;
}

.transcript-notice {
    margin: 0 1;
    padding: 0 1;
}

.notice-warning {
    color: $warning;
}

.notice-error {
    color: $error;
}
"""

TOOL_CARD_CSS = """
ToolCard {
    height: auto;
    margin: 1 0 0 0;
    padding: 0 1;
    border-left: thick $accent;
}
ToolCard:focus {
    background: $boost;
}
ToolCard.status-running { border-left: thick $accent; }
ToolCard.status-awaiting-approval { border-left: thick $warning; }
ToolCard.status-success { border-left: thick $success; }
ToolCard.status-error { border-left: thick $error; }
ToolCard.status-timeout { border-left: thick $warning; }
ToolCard.status-denied { border-left: thick $warning; }
.tool-card-header { height: auto; text-style: bold; }
.tool-card-body { height: auto; padding: 0 0 0 2; }
.tool-card-toggle { height: auto; padding: 0 0 0 2; color: $text-muted; }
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
.approval-feedback {
    margin: 0 0 1 0;
}
.approval-actions {
    height: auto;
}
.approval-actions Button {
    margin: 0 1 0 0;
}
"""
