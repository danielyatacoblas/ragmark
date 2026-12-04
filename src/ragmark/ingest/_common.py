from __future__ import annotations

import re
from pathlib import Path

from ragmark.models import stable_id

_BLANKS = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t\u00a0]+")


def normalize_text(text: str) -> str:
    """Collapse runs of spaces, trim lines and keep at most one blank line."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANKS.sub("\n\n", "\n".join(lines)).strip()


def doc_id_for(path: Path) -> str:
    return stable_id(path.resolve().as_posix())


def first_heading(text: str) -> str | None:
    for line in text.split("\n"):
        m = re.match(r"^#{1,6}\s+(.+)$", line)
        if m:
            return m.group(1).strip()
    return None
