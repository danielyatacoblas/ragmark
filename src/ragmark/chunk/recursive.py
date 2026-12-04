from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ragmark.chunk.base import validate_window

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


class RecursiveChunker:
    """Split on the coarsest separator first (paragraph, line, sentence, word),
    recurse into pieces that are still too long, then greedily merge pieces up to
    ``size`` characters, carrying up to ``overlap`` characters of trailing pieces
    into the next chunk.
    """

    name = "recursive"

    def __init__(
        self,
        size: int = 800,
        overlap: int = 100,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        validate_window(size, overlap)
        self.size = size
        self.overlap = overlap
        self.separators = tuple(separators)

    def split(self, text: str) -> list[tuple[str, dict[str, Any]]]:
        pieces = self._atoms(text.strip(), 0)
        return [(c, {}) for c in self._merge(pieces)]

    def _atoms(self, text: str, level: int) -> list[str]:
        """Pieces no longer than ``size``; each keeps its trailing separator."""
        if len(text) <= self.size:
            return [text] if text.strip() else []
        if level >= len(self.separators):
            return [text[i : i + self.size] for i in range(0, len(text), self.size)]
        sep = self.separators[level]
        parts = text.split(sep)
        out: list[str] = []
        for i, part in enumerate(parts):
            piece = part + sep if i < len(parts) - 1 else part
            if not piece.strip():
                continue
            if len(piece) <= self.size:
                out.append(piece)
            else:
                out.extend(self._atoms(piece, level + 1))
        return out

    def _merge(self, atoms: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        length = 0
        for atom in atoms:
            if current and length + len(atom) > self.size:
                chunks.append("".join(current).strip())
                # Keep trailing atoms as overlap, without exceeding the budget.
                kept: list[str] = []
                kept_len = 0
                for prev in reversed(current):
                    if (
                        kept_len + len(prev) > self.overlap
                        or kept_len + len(prev) + len(atom) > self.size
                    ):
                        break
                    kept.insert(0, prev)
                    kept_len += len(prev)
                current, length = kept, kept_len
            current.append(atom)
            length += len(atom)
        if current:
            tail = "".join(current).strip()
            if tail and (not chunks or tail != chunks[-1]):
                chunks.append(tail)
        return [c for c in chunks if c]
