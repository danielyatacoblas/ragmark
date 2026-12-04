from __future__ import annotations

import importlib
import math
from types import ModuleType

import pytest

from ragmark.embed import FakeEmbedder, make_embedder
from ragmark.embed.st_local import SentenceTransformerEmbedder


def cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_fake_is_deterministic_and_normalized() -> None:
    e = FakeEmbedder(64)
    a, b = e.embed_documents(["hola mundo", "hola mundo"])
    assert a == b and len(a) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-9)
    assert e.embed_query("hola mundo") == a
    assert FakeEmbedder(64).embed_query("hola mundo") == a  # new instance, same vector


def test_fake_similarity_tracks_overlap() -> None:
    e = FakeEmbedder(256)
    q = e.embed_query("política de devoluciones")
    near = e.embed_query("Politica de devolucion del producto")  # accents and plural differ
    far = e.embed_query("horario de la biblioteca municipal")
    assert cos(q, near) > cos(q, far)


def test_fake_empty_text() -> None:
    assert FakeEmbedder(16).embed_query("") == [0.0] * 16


def test_make_embedder_specs() -> None:
    assert make_embedder("fake").spec == "fake:256"
    assert make_embedder("fake:32").dim == 32
    bge = make_embedder("bge-m3")  # lazy: no import, no download
    assert isinstance(bge, SentenceTransformerEmbedder) and bge.spec == "st:BAAI/bge-m3"
    assert make_embedder("st:some/model").spec == "st:some/model"
    with pytest.raises(ValueError):
        make_embedder("openai")


def test_st_missing_dependency_gives_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> ModuleType:
        if name == "sentence_transformers":
            raise ImportError("no module")
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ImportError, match="uv sync --extra local"):
        _ = SentenceTransformerEmbedder("BAAI/bge-m3").dim


@pytest.mark.local_model
def test_bge_m3_real() -> None:  # pragma: no cover - opt-in, downloads ~2 GB
    pytest.importorskip("sentence_transformers")
    e = make_embedder("bge-m3")
    assert e.dim == 1024
    v = e.embed_query("hola")
    assert math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-3)
