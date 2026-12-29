from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass
from html.parser import HTMLParser

_SKIP_TAGS: frozenset[str] = frozenset({"script", "style", "noscript", "svg", "template", "iframe"})
_BLOCK_TAGS: frozenset[str] = frozenset(
    {"p", "div", "section", "article", "main", "header", "footer", "aside", "nav"}
)
_HEADING_TAGS: frozenset[str] = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_BLOCKED_LINK_SCHEMES: frozenset[str] = frozenset({"javascript", "data", "vbscript"})
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_LANG_CLASS_RE = re.compile(r"(?:^|\s)(?:language|lang)-([A-Za-z0-9_+-]+)")


@dataclass(frozen=True)
class ConvertedHTML:
    """Markdown conversion result extracted from an HTML document."""

    title: str
    markdown: str


def html_to_markdown(html: str, *, base_url: str | None = None) -> ConvertedHTML:
    """Convert an HTML document into clean, bounded-whitespace Markdown."""
    parser = _MarkdownParser(base_url=base_url)
    parser.feed(html)
    parser.close()
    return parser.result()


class _MarkdownParser(HTMLParser):
    def __init__(self, *, base_url: str | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._chunks: list[str] = []
        self._title_parts: list[str] = []
        self._skip_depth = 0
        self._in_head = False
        self._in_title = False
        self._in_pre = False
        self._in_code = False
        self._pre_lang = ""
        self._blockquote_depth = 0
        self._list_stack: list[list[int] | None] = []
        self._link_stack: list[tuple[str | None, int, bool]] = []
        self._table_rows: list[list[str]] | None = None
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None

    def result(self) -> ConvertedHTML:
        """Finalize and return the extracted title and normalized Markdown."""
        title = " ".join("".join(self._title_parts).split())
        text = "".join(self._chunks)
        lines = [line.rstrip() for line in text.splitlines()]
        collapsed = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()
        return ConvertedHTML(title=title, markdown=collapsed)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): v or "" for k, v in attrs}
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag == "head":
            self._in_head = True
            return
        if tag == "title" and self._in_head:
            self._in_title = True
            return
        if self._in_head:
            return
        self._dispatch_start(tag, attr_map)

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if tag == "head":
            self._in_head = False
            return
        if tag == "title":
            self._in_title = False
            return
        if self._in_head:
            return
        self._dispatch_end(tag)

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._skip_depth > 0 or self._in_head or not data:
            return
        if self._current_cell is not None:
            normalized = " ".join(data.split())
            if normalized:
                self._current_cell.append(normalized)
            return
        if self._in_pre:
            self._chunks.append(data)
            return
        collapsed = re.sub(r"\s+", " ", data)
        if not collapsed.strip() and self._ends_with_whitespace():
            return
        self._chunks.append(collapsed)

    def _dispatch_start(self, tag: str, attrs: dict[str, str]) -> None:
        if self._start_block_tag(tag, attrs):
            return
        self._start_inline_or_table_tag(tag, attrs)

    def _start_block_tag(self, tag: str, attrs: dict[str, str]) -> bool:
        if tag in _HEADING_TAGS:
            self._ensure_blank_line()
            self._chunks.append("#" * int(tag[1]) + " ")
        elif tag in _BLOCK_TAGS:
            self._ensure_blank_line()
        elif tag == "hr":
            self._ensure_blank_line()
            self._chunks.append("---\n\n")
        elif tag == "blockquote":
            self._blockquote_depth += 1
            self._ensure_blank_line()
            self._chunks.append("> ")
        elif tag == "pre":
            self._in_pre = True
            self._pre_lang = _detect_lang(attrs.get("class", ""))
            self._ensure_blank_line()
            self._chunks.append(f"```{self._pre_lang}\n")
        elif tag in {"ul", "ol"}:
            self._ensure_newline()
            self._list_stack.append([1] if tag == "ol" else None)
        elif tag == "li":
            self._start_list_item()
        else:
            return False
        return True

    def _start_inline_or_table_tag(self, tag: str, attrs: dict[str, str]) -> None:
        if tag == "br":
            self._emit_text("\n")
        elif tag == "code":
            self._start_code(attrs)
        elif tag in {"strong", "b"}:
            self._emit_text("**")
        elif tag in {"em", "i"}:
            self._emit_text("*")
        elif tag == "a":
            href = _resolve_link(attrs.get("href", ""), self._base_url)
            in_cell = self._current_cell is not None
            start_idx = (
                len(self._current_cell) if self._current_cell is not None else len(self._chunks)
            )
            self._link_stack.append((href, start_idx, in_cell))
        elif tag == "img":
            self._emit_image(attrs)
        elif tag == "table":
            self._table_rows = []
        elif tag == "tr" and self._table_rows is not None:
            self._current_row = []
        elif tag in {"th", "td"} and self._current_row is not None:
            self._current_cell = []

    def _dispatch_end(self, tag: str) -> None:
        if self._end_block_tag(tag):
            return
        self._end_inline_or_table_tag(tag)

    def _end_block_tag(self, tag: str) -> bool:
        if tag in _HEADING_TAGS or tag in _BLOCK_TAGS:
            self._ensure_blank_line()
        elif tag == "blockquote":
            self._blockquote_depth = max(0, self._blockquote_depth - 1)
            self._ensure_blank_line()
        elif tag == "pre":
            self._end_pre()
        elif tag in {"ul", "ol"}:
            if self._list_stack:
                self._list_stack.pop()
            if not self._list_stack:
                self._ensure_blank_line()
        elif tag == "li":
            self._ensure_newline()
        else:
            return False
        return True

    def _end_inline_or_table_tag(self, tag: str) -> None:
        if tag == "code":
            if self._in_code and not self._in_pre:
                self._emit_text("`")
            self._in_code = False
        elif tag in {"strong", "b"}:
            self._emit_text("**")
        elif tag in {"em", "i"}:
            self._emit_text("*")
        elif tag == "a":
            self._end_link()
        else:
            self._end_table_tag(tag)

    def _end_table_tag(self, tag: str) -> None:
        if tag in {"th", "td"} and self._current_cell is not None:
            if self._current_row is not None:
                self._current_row.append(" ".join(self._current_cell).strip())
            self._current_cell = None
        elif tag == "tr" and self._current_row is not None:
            if self._table_rows is not None and any(self._current_row):
                self._table_rows.append(self._current_row)
            self._current_row = None
        elif tag == "table" and self._table_rows is not None:
            self._flush_table()

    def _start_code(self, attrs: dict[str, str]) -> None:
        self._in_code = True
        if self._in_pre:
            if not self._pre_lang:
                lang = _detect_lang(attrs.get("class", ""))
                if lang and self._chunks and self._chunks[-1] == "```\n":
                    self._chunks[-1] = f"```{lang}\n"
                    self._pre_lang = lang
        else:
            self._emit_text("`")

    def _end_pre(self) -> None:
        if self._chunks and not self._chunks[-1].endswith("\n"):
            self._chunks.append("\n")
        self._chunks.append("```\n\n")
        self._in_pre = False
        self._pre_lang = ""

    def _start_list_item(self) -> None:
        self._ensure_newline()
        indent = "  " * max(0, len(self._list_stack) - 1)
        if self._list_stack and self._list_stack[-1] is not None:
            counter = self._list_stack[-1]
            marker = f"{counter[0]}. "
            counter[0] += 1
        else:
            marker = "- "
        self._chunks.append(f"{indent}{marker}")

    def _end_link(self) -> None:
        if not self._link_stack:
            return
        href, start_idx, in_cell = self._link_stack.pop()
        if not href:
            return
        if in_cell:
            if self._current_cell is None:
                return
            label = " ".join(self._current_cell[start_idx:]).strip()
            if not label or label == href:
                return
            del self._current_cell[start_idx:]
            self._current_cell.append(f"[{label}]({href})")
            return
        label = "".join(self._chunks[start_idx:]).strip()
        if not label or label == href:
            return
        del self._chunks[start_idx:]
        self._chunks.append(f"[{label}]({href})")

    def _emit_image(self, attrs: dict[str, str]) -> None:
        alt = attrs.get("alt", "").strip()
        if not alt:
            return
        src = _resolve_link(attrs.get("src", ""), self._base_url)
        if src:
            self._emit_text(f"![{alt}]({src})")
        else:
            self._emit_text(alt)

    def _flush_table(self) -> None:
        rows = self._table_rows or []
        self._table_rows = None
        if not rows:
            return
        width = max(len(row) for row in rows)
        padded = [row + [""] * (width - len(row)) for row in rows]
        self._ensure_blank_line()
        self._chunks.append("| " + " | ".join(padded[0]) + " |\n")
        self._chunks.append("| " + " | ".join(["---"] * width) + " |\n")
        for row in padded[1:]:
            self._chunks.append("| " + " | ".join(row) + " |\n")
        self._chunks.append("\n")

    def _emit_text(self, text: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(text)
        else:
            self._chunks.append(text)

    def _ensure_newline(self) -> None:
        if self._chunks and not self._chunks[-1].endswith("\n"):
            self._chunks.append("\n")

    def _ensure_blank_line(self) -> None:
        if not self._chunks:
            return
        tail = "".join(self._chunks[-2:])
        if tail.endswith("\n\n"):
            return
        if tail.endswith("\n"):
            self._chunks.append("\n")
        else:
            self._chunks.append("\n\n")

    def _ends_with_whitespace(self) -> bool:
        if not self._chunks:
            return True
        last = self._chunks[-1]
        return not last or last[-1].isspace()


def _detect_lang(class_attr: str) -> str:
    match = _LANG_CLASS_RE.search(class_attr)
    return match.group(1) if match else ""


def _resolve_link(raw_href: str, base_url: str | None) -> str | None:
    href = raw_href.strip()
    if not href or href.startswith("#"):
        return None
    parsed = urllib.parse.urlsplit(href)
    if parsed.scheme.lower() in _BLOCKED_LINK_SCHEMES:
        return None
    if base_url and not parsed.scheme:
        resolved = urllib.parse.urljoin(base_url, href)
        res_scheme = urllib.parse.urlsplit(resolved).scheme.lower()
        if res_scheme in _BLOCKED_LINK_SCHEMES:
            return None
        return resolved
    return href
