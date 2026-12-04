from __future__ import annotations

from typing import Any

from ragmark.chunk.base import validate_window


class FixedChunker:
    """Sliding window of ``size`` characters with ``overlap`` characters shared.

    Window ends snap back to the last whitespace when one exists in the second half
    of the window, so words are not cut in two.
    """

    name = "fixed"

    def __init__(self, size: int = 800, overlap: int = 100) -> None:
        validate_window(size, overlap)
        self.size = size
        self.overlap = overlap

    def split(self, text: str) -> list[tuple[str, dict[str, Any]]]:
        text = text.strip()
        out: list[tuple[str, dict[str, Any]]] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + self.size, n)
            if end < n:
                cut = text.rfind(" ", start + self.size // 2, end)
                cut = max(cut, text.rfind("\n", start + self.size // 2, end))
                if cut > start:
                    end = cut
            piece = text[start:end].strip()
            if piece:
                out.append((piece, {"start": start, "end": end}))
            if end >= n:
                break
            next_start = max(end - self.overlap, start + 1)
            # Start the overlap at a word boundary when one exists before ``end``.
            start = next_start
            if self.overlap and not text[next_start - 1].isspace():
                candidates = (text.find(" ", next_start, end), text.find("\n", next_start, end))
                found = [i for i in candidates if i != -1]
                if found:
                    start = min(found) + 1
        return out
