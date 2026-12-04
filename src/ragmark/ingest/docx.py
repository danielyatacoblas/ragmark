from __future__ import annotations

import re
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from ragmark.ingest._common import doc_id_for, first_heading, normalize_text
from ragmark.models import Document

_HEADING_STYLE = re.compile(r"^Heading ([1-6])$")


def _table_lines(table: Table) -> list[str]:
    lines: list[str] = []
    for row in table.rows:
        seen: set[int] = set()
        cells: list[str] = []
        for cell in row.cells:  # a merged cell repeats once per grid column it spans
            key = id(cell._tc)  # pyright: ignore[reportPrivateUsage]
            if key in seen:
                continue
            seen.add(key)
            if text := cell.text.strip():
                cells.append(text)
        if cells:
            lines.append(" | ".join(cells))
    return [*lines, ""]


def parse_docx(path: Path) -> Document:
    """Paragraphs and tables in reading order; Title/Heading styles become ``#`` lines."""
    document = docx.Document(str(path))
    lines: list[str] = []
    in_list = False
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            if in_list:
                lines.append("")
                in_list = False
            lines.extend(_table_lines(block))
            continue
        para: Paragraph = block
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name if para.style is not None else "") or ""
        is_list = style.startswith("List")
        if in_list and not is_list:
            lines.append("")
        in_list = is_list
        heading = _HEADING_STYLE.match(style)
        if style == "Title":
            lines.extend([f"# {text}", ""])
        elif heading:
            lines.extend([f"{'#' * int(heading.group(1))} {text}", ""])
        elif is_list:
            lines.append(f"- {text}")
        else:
            lines.extend([text, ""])
    text = normalize_text("\n".join(lines))
    core_title = document.core_properties.title or None
    return Document(
        id=doc_id_for(path),
        source=str(path),
        text=text,
        format="docx",
        title=core_title or first_heading(text),
    )
