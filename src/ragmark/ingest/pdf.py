from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from ragmark.ingest._common import doc_id_for, normalize_text
from ragmark.models import Document


def parse_pdf(path: Path) -> Document:
    """Extract the text layer of a PDF. Scanned PDFs (no text layer) give empty text; no OCR."""
    reader = PdfReader(path)
    pages = [normalize_text(page.extract_text() or "") for page in reader.pages]
    text = "\n\n".join(p for p in pages if p)
    meta_title = reader.metadata.title if reader.metadata else None
    return Document(
        id=doc_id_for(path),
        source=str(path),
        text=text,
        format="pdf",
        title=meta_title or None,
        metadata={"pages": len(reader.pages)},
    )
