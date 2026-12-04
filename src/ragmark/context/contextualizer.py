"""Contextual retrieval: prepend a short, LLM-written context to every chunk.

The whole document goes in ``cache_prefix`` so providers with prompt caching (Claude)
pay full price for it once per document. A disk cache makes reruns free.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragmark.llm.base import LLM, Message
from ragmark.models import Chunk, Document

SYSTEM_PROMPT = (
    "You write short retrieval context for document chunks. "
    "Reply in the language of the document. Reply with the context only."
)

CHUNK_PROMPT = (
    "Here is a chunk from the document above:\n"
    "<chunk>\n{chunk}\n</chunk>\n"
    "In 1-2 sentences, situate this chunk within the whole document "
    "(what it is about and where it fits) to improve search retrieval."
)


@dataclass(slots=True)
class ContextStats:
    calls: int = 0
    cache_hits: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read_tokens: int = 0
    cost_usd_estimated: float = 0.0


class Contextualizer:
    def __init__(self, llm: LLM, cache_path: Path | None = None, max_tokens: int = 150) -> None:
        self.llm = llm
        self.cache_path = cache_path
        self.max_tokens = max_tokens
        self.stats = ContextStats()
        self._cache: dict[str, dict[str, str]] = {}
        if cache_path is not None and cache_path.exists():
            loaded: Any = json.loads(cache_path.read_text(encoding="utf-8"))
            self._cache = {
                str(k): {"context": str(v["context"]), "source": str(v["source"])}
                for k, v in loaded.items()
            }

    def _key(self, doc: Document, chunk: Chunk) -> str:
        raw = "\x1f".join([self.llm.provider, self.llm.model, doc.id, chunk.text])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def contextualize(self, doc: Document, chunks: list[Chunk]) -> list[Chunk]:
        prefix = f"<document>\n{doc.text}\n</document>"
        out: list[Chunk] = []
        dirty = False
        for chunk in chunks:
            key = self._key(doc, chunk)
            entry = self._cache.get(key)
            if entry is not None:
                self.stats.cache_hits += 1
            else:
                resp = self.llm.complete(
                    [Message("user", CHUNK_PROMPT.format(chunk=chunk.text))],
                    system=SYSTEM_PROMPT,
                    max_tokens=self.max_tokens,
                    cache_prefix=prefix,
                )
                self.stats.calls += 1
                self.stats.tokens_in += resp.tokens_in
                self.stats.tokens_out += resp.tokens_out
                self.stats.cache_read_tokens += resp.cache_read_tokens
                self.stats.cost_usd_estimated += resp.cost_usd_estimated
                entry = {"context": resp.text.strip(), "source": resp.source}
                self._cache[key] = entry
                dirty = True
            context = entry["context"]
            text = f"{context}\n\n{chunk.text}" if context else chunk.text
            out.append(
                Chunk(
                    id=chunk.id,
                    doc_id=chunk.doc_id,
                    index=chunk.index,
                    text=text,
                    metadata={
                        **chunk.metadata,
                        "context": context,
                        "context_source": entry["source"],
                    },
                )
            )
        if dirty:
            self._save()
        return out

    def _save(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=1), encoding="utf-8"
        )
