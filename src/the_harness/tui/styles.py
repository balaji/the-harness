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
