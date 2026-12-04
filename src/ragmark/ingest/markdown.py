from __future__ import annotations

import re
from pathlib import Path

from ragmark.ingest._common import doc_id_for, first_heading, normalize_text
from ragmark.models import Document

_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)


def parse_markdown(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    text = normalize_text(_FRONT_MATTER.sub("", raw))
    return Document(
        id=doc_id_for(path),
        source=str(path),
        text=text,
        format="md",
        title=first_heading(text),
    )
