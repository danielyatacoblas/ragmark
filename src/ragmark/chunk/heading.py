from __future__ import annotations

import re
from typing import Any

from ragmark.chunk.base import validate_window
from ragmark.chunk.recursive import RecursiveChunker

# A closing "#" run only counts when a space precedes it, so "C#" survives.
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


class HeadingChunker:
    """One chunk per Markdown section (parsers emit ``#`` headings for every format).

    Each chunk starts with its section heading and records the heading path in
    ``metadata["headings"]``. Sections longer than ``size`` are split with
    :class:`RecursiveChunker`; the heading line is repeated on each piece so every
    chunk keeps its context. Headings with no body are folded into the path of the
    next section.
    """

    name = "heading"

    def __init__(self, size: int = 1200, overlap: int = 100) -> None:
        validate_window(size, overlap)
        self.size = size
        self.overlap = overlap

    def _sections(self, text: str) -> list[tuple[list[str], str]]:
        sections: list[tuple[list[str], str]] = []
        path: list[tuple[int, str]] = []
        body: list[str] = []

        def flush() -> None:
            content = "\n".join(body).strip()
            if content:
                sections.append(([t for _, t in path], content))

        in_fence = False
        for line in text.split("\n"):
            if _FENCE.match(line):
                in_fence = not in_fence
            m = None if in_fence else _HEADING.match(line)
            if not m:
                body.append(line)
                continue
            flush()
            body = []
            level = len(m.group(1))
            path = [(lvl, t) for lvl, t in path if lvl < level]
            path.append((level, m.group(2)))
        flush()
        return sections

    def split(self, text: str) -> list[tuple[str, dict[str, Any]]]:
        out: list[tuple[str, dict[str, Any]]] = []
        for headings, body in self._sections(text):
            header = f"{headings[-1]}\n\n" if headings else ""
            meta: dict[str, Any] = {"headings": headings}
            if len(header) + len(body) <= self.size:
                out.append((header + body, dict(meta)))
                continue
            budget = self.size - len(header)
            if budget <= 0 or budget < self.size // 4:
                header, budget = "", self.size  # heading too long to repeat: body alone
            sub = RecursiveChunker(size=budget, overlap=min(self.overlap, budget - 1))
            for piece, _ in sub.split(body):
                out.append((header + piece, dict(meta)))
        return out
