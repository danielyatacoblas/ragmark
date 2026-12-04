from __future__ import annotations

from pathlib import Path

import pytest

from ragmark.ingest import iter_files, load_documents, parse_file
from ragmark.ingest.loader import UnsupportedFormatError


def test_markdown(examples: Path) -> None:
    doc = parse_file(examples / "rag-hibrido.md")
    assert doc.format == "md"
    assert doc.title == "Guía de RAG híbrido"
    assert "title: Guía" not in doc.text  # front matter removed
    assert "## Búsqueda léxica con BM25" in doc.text
    assert "Reciprocal Rank Fusion" in doc.text


def test_html(examples: Path) -> None:
    doc = parse_file(examples / "horario-biblioteca.html")
    assert doc.format == "html"
    assert doc.title == "Biblioteca Municipal: horarios y servicios"
    assert "# Biblioteca Municipal" in doc.text
    assert "## Préstamo de libros" in doc.text
    assert "- Wifi gratuito para socios." in doc.text
    assert "sábados de 10:00 a 14:00" in doc.text
    for noise in ("console.log", "font-family", "Contacto", "©"):
        assert noise not in doc.text


def test_pdf(examples: Path) -> None:
    doc = parse_file(examples / "politica-devoluciones.pdf")
    assert doc.format == "pdf"
    assert doc.metadata["pages"] == 1
    assert doc.title == "Politica de devoluciones"
    assert "30 días posteriores a la compra" in doc.text
    assert "No se aceptan devoluciones" in doc.text


def test_docx(examples: Path) -> None:
    doc = parse_file(examples / "manual-bienvenida.docx")
    assert doc.format == "docx"
    assert doc.title == "Manual de bienvenida"
    assert "# Primer día" in doc.text
    assert "- Configurar la autenticación en dos pasos" in doc.text
    assert "30 días de vacaciones" in doc.text
    assert "Soporte TI | Mesa de ayuda, anexo 200" in doc.text


def test_doc_id_is_stable(examples: Path) -> None:
    a = parse_file(examples / "rag-hibrido.md")
    b = parse_file(examples / "rag-hibrido.md")
    assert a.id == b.id and len(a.id) == 16


def test_iter_files_expands_folders_and_filters(tmp_path: Path, examples: Path) -> None:
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.md").write_text("# A\n\ntexto", encoding="utf-8")
    assert [p.name for p in iter_files([tmp_path])] == ["a.md"]
    assert len(load_documents([examples])) == 4


def test_unsupported_and_missing(tmp_path: Path) -> None:
    bad = tmp_path / "x.txt"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        parse_file(bad)
    with pytest.raises(FileNotFoundError):
        list(iter_files([tmp_path / "nope.md"]))


def test_html_edge_cases(tmp_path: Path) -> None:
    page = tmp_path / "t.html"
    page.write_text(
        "<html><body><header>site menu</header><article><header><h1>Main Title</h1></header>"
        "<p>un<em>believ</em>able <b>world</b>!</p><!-- secret note --></article>"
        "<footer>legal</footer></body></html>",
        encoding="utf-8",
    )
    text = parse_file(page).text
    assert text.startswith("# Main Title")
    assert "unbelievable world!" in text
    for gone in ("secret note", "site menu", "legal"):
        assert gone not in text


def test_docx_order_and_merged_cells(tmp_path: Path) -> None:
    import docx

    d = docx.Document()
    d.add_paragraph("antes")
    table = d.add_table(rows=1, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "A"
    table.cell(0, 2).text = "B"
    d.add_paragraph("después")
    path = tmp_path / "x.docx"
    d.save(str(path))
    assert parse_file(path).text == "antes\n\nA | B\n\ndespués"
