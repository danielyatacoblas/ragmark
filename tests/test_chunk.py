from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path

import pytest

from ragmark.chunk import (
    ChunkConfig,
    FixedChunker,
    HeadingChunker,
    RecursiveChunker,
    build_chunker,
    chunk_documents,
    load_chunk_config,
)
from ragmark.models import Document

LONG = "\n\n".join(
    f"Párrafo {i}. " + " ".join(f"palabra{i}_{j}" for j in range(30)) for i in range(12)
)


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text))


@pytest.mark.parametrize("chunker", [FixedChunker(300, 50), RecursiveChunker(300, 50)])
def test_size_limit_and_coverage(chunker: FixedChunker | RecursiveChunker) -> None:
    pieces = [t for t, _ in chunker.split(LONG)]
    assert len(pieces) > 1
    assert all(0 < len(p) <= 300 for p in pieces)
    assert words(LONG) == set().union(*(words(p) for p in pieces))


def test_fixed_overlap_and_word_boundaries() -> None:
    pieces = FixedChunker(200, 60).split(LONG)
    for (a, ma), (b, _) in pairwise(pieces):
        assert ma["end"] > 0
        first_word = b.split()[0]
        assert first_word in a  # overlap carries text from the previous chunk
        assert re.fullmatch(r"[\w.]+", first_word)  # starts on a whole word


def test_recursive_prefers_paragraphs() -> None:
    text = "uno dos tres.\n\ncuatro cinco seis.\n\nsiete ocho nueve."
    assert [t for t, _ in RecursiveChunker(40, 0).split(text)] == [
        "uno dos tres.\n\ncuatro cinco seis.",
        "siete ocho nueve.",
    ]


def test_heading_paths_and_split() -> None:
    text = (
        "# Manual\n\nIntro corta.\n\n## Vacaciones\n\nTreinta días.\n\n"
        "## Vacío\n\n### Detalle\n\n" + LONG
    )
    pieces = HeadingChunker(400, 40).split(text)
    assert pieces[0] == ("Manual\n\nIntro corta.", {"headings": ["Manual"]})
    assert pieces[1][1]["headings"] == ["Manual", "Vacaciones"]
    detail = [p for p in pieces if p[1]["headings"] == ["Manual", "Vacío", "Detalle"]]
    assert len(detail) > 1  # long section split
    assert all(t.startswith("Detalle\n\n") and len(t) <= 400 for t, _ in detail)
    assert not any(m["headings"] == ["Manual", "Vacío"] for _, m in pieces)  # empty section


def test_chunk_documents_ids_and_metadata() -> None:
    doc = Document(
        id="d1", source="x.md", text="# T\n\nhola\n\n## S\n\nmundo", format="md", title="T"
    )
    chunks = chunk_documents([doc], HeadingChunker())
    assert [c.index for c in chunks] == [0, 1]
    assert len({c.id for c in chunks}) == 2
    assert chunks[1].metadata == {"strategy": "heading", "headings": ["T", "S"], "title": "T"}
    assert chunk_documents([doc], HeadingChunker())[0].id == chunks[0].id  # deterministic


def test_invalid_params() -> None:
    with pytest.raises(ValueError):
        FixedChunker(0, 0)
    with pytest.raises(ValueError):
        RecursiveChunker(100, 100)


def test_yaml_config(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("chunker:\n  strategy: fixed\n  size: 500\n  overlap: 20\n", encoding="utf-8")
    config = load_chunk_config(cfg)
    assert config == ChunkConfig("fixed", 500, 20)
    chunker = build_chunker(config)
    assert isinstance(chunker, FixedChunker) and chunker.size == 500
    assert isinstance(build_chunker(ChunkConfig()), HeadingChunker)
    cfg.write_text("chunker:\n  strategy: magic\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strategy"):
        load_chunk_config(cfg)
    cfg.write_text("chunker:\n  sise: 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_chunk_config(cfg)


def test_repo_config_loads() -> None:
    root = Path(__file__).resolve().parent.parent
    assert load_chunk_config(root / "configs" / "chunking.yaml").strategy == "heading"


def test_heading_keeps_trailing_hash_and_ignores_code_fences() -> None:
    text = "# Intro to C#\n\nHola.\n\n## Setup\n\n```bash\n# install deps\npip install x\n```\n"
    pieces = HeadingChunker().split(text)
    assert pieces[0][1]["headings"] == ["Intro to C#"]
    assert len(pieces) == 2
    assert "# install deps" in pieces[1][0] and pieces[1][0].endswith("```")


def test_heading_long_title_never_exceeds_size() -> None:
    text = "# " + "t" * 80 + "\n\n" + LONG
    pieces = HeadingChunker(100, 10).split(text)
    assert all(len(t) <= 100 for t, _ in pieces)
    assert HeadingChunker(3, 0).split("# a\n\nbcdefgh")  # tiny sizes do not crash
