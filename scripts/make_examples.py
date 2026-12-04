"""Regenerate the binary example files (PDF and DOCX) in ``examples/``.

Usage: ``uv run python scripts/make_examples.py``. The PDF is written by hand (one
page, standard Helvetica font, WinAnsi encoding) so no PDF-writing dependency is needed.
"""

from __future__ import annotations

from pathlib import Path

import docx

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

PDF_LINES = [
    "Politica de devoluciones de la tienda",
    "",
    "El cliente puede devolver un producto dentro de los 30 días posteriores a la compra.",
    "El producto debe estar sin uso y con su empaque original.",
    "El reembolso se hace al mismo medio de pago en un plazo de 7 días hábiles.",
    "",
    "Productos sin devolución",
    "",
    "No se aceptan devoluciones de ropa interior, alimentos ni tarjetas de regalo.",
]


def _pdf_escape(text: str) -> bytes:
    raw = text.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def write_pdf(path: Path, lines: list[str], title: str) -> None:
    content = bytearray(b"BT /F1 12 Tf 72 770 Td 16 TL\n")
    for line in lines:
        content += b"(" + _pdf_escape(line) + b") Tj T*\n"
    content += b"ET\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Length "
        + str(len(content)).encode()
        + b" >>\nstream\n"
        + bytes(content)
        + b"endstream",
        b"<< /Title (" + _pdf_escape(title) + b") >>",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {len(objects)} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))


def write_docx(path: Path) -> None:
    d = docx.Document()
    d.core_properties.title = "Manual de bienvenida"
    d.add_heading("Manual de bienvenida", level=0)
    d.add_paragraph("Este manual explica los primeros pasos de una persona nueva en el equipo.")
    d.add_heading("Primer día", level=1)
    d.add_paragraph("El primer día se entregan la laptop, el correo corporativo y la credencial.")
    d.add_paragraph("Revisar la política de seguridad", style="List Bullet")
    d.add_paragraph("Configurar la autenticación en dos pasos", style="List Bullet")
    d.add_heading("Vacaciones", level=1)
    d.add_paragraph(
        "Cada persona tiene 30 días de vacaciones al año. Se piden con dos semanas de aviso."
    )
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Área"
    table.cell(0, 1).text = "Contacto"
    table.cell(1, 0).text = "Soporte TI"
    table.cell(1, 1).text = "Mesa de ayuda, anexo 200"
    path.parent.mkdir(parents=True, exist_ok=True)
    d.save(str(path))


def main() -> None:
    EXAMPLES.mkdir(exist_ok=True)
    write_pdf(EXAMPLES / "politica-devoluciones.pdf", PDF_LINES, "Politica de devoluciones")
    write_docx(EXAMPLES / "manual-bienvenida.docx")
    print(f"examples written to {EXAMPLES}")


if __name__ == "__main__":
    main()
