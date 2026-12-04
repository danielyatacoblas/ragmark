from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup
from bs4.element import NavigableString, PreformattedString, Tag

from ragmark.ingest._common import doc_id_for, first_heading, normalize_text
from ragmark.models import Document

_DROP = ("script", "style", "noscript", "template", "nav", "svg", "form")
# Page chrome; kept when nested in content (an <article> often has its own <header>).
_CHROME = ("header", "footer", "aside")
_CONTENT = ("article", "main", "section")
_HEADINGS = {f"h{i}": i for i in range(1, 7)}
_BLOCKS = frozenset(
    [
        "p",
        "div",
        "section",
        "article",
        "main",
        "blockquote",
        "pre",
        "table",
        "tr",
        "br",
        "ul",
        "ol",
        "header",
        "footer",
        "aside",
        "figure",
        "figcaption",
        "dl",
        "dt",
        "dd",
    ]
)


def _inline_text(tag: Tag) -> str:
    return " ".join(tag.get_text().split())


def _walk(node: Tag, out: list[str]) -> None:
    for child in node.children:
        if isinstance(child, PreformattedString):  # comments, doctype, CDATA
            continue
        if isinstance(child, NavigableString):
            out.append(str(child))
            continue
        if not isinstance(child, Tag):
            continue
        name = child.name
        if name in _HEADINGS:
            out.append(f"\n\n{'#' * _HEADINGS[name]} {_inline_text(child)}\n\n")
        elif name == "li":
            out.append(f"\n- {_inline_text(child)}\n")
        elif name in _BLOCKS:
            out.append("\n\n")
            _walk(child, out)
            out.append("\n\n")
        else:
            _walk(child, out)


def parse_html(path: Path) -> Document:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup.find_all(_DROP):
        tag.decompose()
    for tag in soup.find_all(_CHROME):
        if tag.find_parent(_CONTENT) is None:
            tag.decompose()
    title_tag = soup.find("title")
    html_title = _inline_text(title_tag) if isinstance(title_tag, Tag) else None
    body = soup.body or soup
    parts: list[str] = []
    _walk(body, parts)
    lines = normalize_text("".join(parts)).split("\n")
    # List items arrive as "- x" lines separated by blank lines; keep lists tight.
    tight: list[str] = []
    for i, line in enumerate(lines):
        prev = tight[-1] if tight else ""
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if not line and prev.startswith("- ") and nxt.startswith("- "):
            continue
        tight.append(line)
    text = "\n".join(tight)
    return Document(
        id=doc_id_for(path),
        source=str(path),
        text=text,
        format="html",
        title=html_title or first_heading(text),
    )
