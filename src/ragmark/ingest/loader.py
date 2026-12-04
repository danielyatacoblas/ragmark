"""Dispatch files to the right parser."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from ragmark.ingest.docx import parse_docx
from ragmark.ingest.html import parse_html
from ragmark.ingest.markdown import parse_markdown
from ragmark.ingest.pdf import parse_pdf
from ragmark.models import Document

Parser = Callable[[Path], Document]

PARSERS: dict[str, Parser] = {
    ".md": parse_markdown,
    ".markdown": parse_markdown,
    ".html": parse_html,
    ".htm": parse_html,
    ".pdf": parse_pdf,
    ".docx": parse_docx,
}
SUPPORTED_SUFFIXES = frozenset(PARSERS)


class UnsupportedFormatError(ValueError):
    pass


def parse_file(path: str | Path) -> Document:
    p = Path(path)
    parser = PARSERS.get(p.suffix.lower())
    if parser is None:
        raise UnsupportedFormatError(f"unsupported file type: {p.suffix or '(none)'} ({p})")
    return parser(p)


def iter_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """Expand files and directories (recursively) into supported files, sorted."""
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            yield from sorted(
                f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
            )
        elif p.is_file():
            yield p
        else:
            raise FileNotFoundError(p)


def load_documents(paths: Iterable[str | Path]) -> list[Document]:
    return [parse_file(f) for f in iter_files(paths)]
