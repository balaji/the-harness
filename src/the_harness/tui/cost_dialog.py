from __future__ import annotations

from the_harness.tui.info_dialog import InfoDialog

_DEFAULT_HEADER = "Session cost summary"
_REPORT_PREFIX = "Session cost summary:"
_HINT_TEXT = "Enter / Esc dismiss"


class CostDialog(InfoDialog):
    """Dismissible overlay displaying session token usage and estimated cost."""

    def __init__(
        self,
        report: str,
        *,
        id: str | None = None,  # noqa: A002
    ) -> None:
        self._report = report
        header, body = _split_report(report)
        super().__init__(header, body, hint=_HINT_TEXT, id=id)

    @property
    def report(self) -> str:
        """Return the raw formatted session cost report shown in the dialog."""
        return self._report


def _split_report(report: str) -> tuple[str, str]:
    lines = report.splitlines()
    if lines and lines[0].strip() == _REPORT_PREFIX:
        body_lines = [line.removeprefix("  ") for line in lines[1:]]
        return (_DEFAULT_HEADER, "\n".join(body_lines))
    return (_DEFAULT_HEADER, report)
