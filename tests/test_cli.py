"""End-to-end: ``ragmark ingest examples/`` then ``ragmark query`` (week 2 done criterion)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragmark.chunk import HeadingChunker
from ragmark.cli import main
from ragmark.embed import FakeEmbedder
from ragmark.pipeline import ingest
from ragmark.store import SQLiteVecStore


def run_json(capsys: pytest.CaptureFixture[str], *argv: str) -> list[dict[str, object]]:
    assert main([*argv, "--json"]) == 0
    return json.loads(capsys.readouterr().out)["hits"]


def test_ingest_and_query(
    tmp_path: Path, examples: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "idx.db")
    assert main(["ingest", str(examples), "--db", db]) == 0
    out = capsys.readouterr().out
    assert "ingested 4 documents" in out

    hits = run_json(capsys, "query", "¿Cuántos días tengo para devolver un producto?", "--db", db)
    assert len(hits) == 5
    assert [h["rank"] for h in hits] == [1, 2, 3, 4, 5]
    scores = [float(h["score"]) for h in hits]  # pyright: ignore[reportArgumentType]
    assert scores == sorted(scores, reverse=True)
    assert str(hits[0]["source"]).endswith("politica-devoluciones.pdf")

    bm25 = run_json(capsys, "query", "vacaciones", "--db", db, "--method", "bm25", "-k", "3")
    assert str(bm25[0]["source"]).endswith("manual-bienvenida.docx")
    assert bm25[0]["headings"] == ["Vacaciones"]

    assert main(["query", "horario de la biblioteca los sábados", "--db", db]) == 0
    text = capsys.readouterr().out
    assert text.startswith("1. [") and "horario-biblioteca.html" in text


def test_reingest_is_idempotent(tmp_path: Path, examples: Path) -> None:
    db = tmp_path / "idx.db"
    emb = FakeEmbedder()
    with SQLiteVecStore(db, emb.spec, emb.dim) as store:
        first = ingest([examples], store, emb, HeadingChunker())
        ingest([examples], store, emb, HeadingChunker())
        assert store.count_documents() == 4
        assert store.count_chunks() == first.chunks


def test_strategy_override_and_mismatch(
    tmp_path: Path, examples: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "idx.db")
    args = ["ingest", str(examples), "--db", db, "--strategy", "fixed", "--size", "150"]
    assert main([*args, "--overlap", "20"]) == 0
    assert "chunker fixed size=150 overlap=20" in capsys.readouterr().out
    assert main(["ingest", str(examples), "--db", db, "--embedder", "fake:64"]) == 2
    assert "was built with" in capsys.readouterr().err


def test_empty_files_are_skipped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "empty.md").write_text("   \n", encoding="utf-8")
    (tmp_path / "docs" / "ok.md").write_text("# Hola\n\nmundo", encoding="utf-8")
    assert main(["ingest", str(tmp_path / "docs"), "--db", str(tmp_path / "i.db")]) == 0
    captured = capsys.readouterr()
    assert "ingested 1 documents" in captured.out
    assert "skipped (no text)" in captured.err and "empty.md" in captured.err


def test_query_without_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["query", "x", "--db", str(tmp_path / "none.db")]) == 2
    assert "index not found" in capsys.readouterr().err


def test_query_answer_and_methods(
    tmp_path: Path, examples: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "idx.db")
    assert main(["ingest", str(examples), "--db", db]) == 0
    capsys.readouterr()
    assert main(["query", "días de vacaciones al año", "--db", db, "--answer", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["method"] == "hybrid"
    assert payload["answer"]["source"] == "synthetic"
    assert payload["answer"]["citations"][0]["supported"] is True
    assert main(["query", "vacaciones", "--db", db, "--llm", "mock", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["answer"]["source"] == "synthetic"
    for method in ("vector", "bm25", "full"):
        assert main(["query", "vacaciones", "--db", db, "--method", method]) == 0
    capsys.readouterr()


def test_paid_llm_refused_without_spend(
    tmp_path: Path,
    examples: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAGMARK_ALLOW_SPEND", raising=False)
    db = str(tmp_path / "idx.db")
    assert main(["ingest", str(examples), "--db", db]) == 0
    assert main(["query", "x", "--db", db, "--llm", "anthropic:claude-haiku-5-5"]) == 2
    assert "paid API" in capsys.readouterr().err


def test_eval_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = Path(__file__).resolve().parent.parent / "corpora" / "ragmark-demo-es"
    db = str(tmp_path / "idx.db")
    assert main(["ingest", str(root / "docs"), "--db", db]) == 0
    capsys.readouterr()
    assert main(["eval", str(root / "queries.json"), "--db", db, "--method", "bm25"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "rows" not in report
