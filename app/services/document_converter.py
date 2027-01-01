"""Turns uploaded documents into PDFs so every format goes through the same pipeline.

PDFs pass through untouched. Word, Markdown, HTML, and plain text files are laid out
as A4 pages, which gives them page numbers and page images to cite.
"""

import base64
import html
import io
import zipfile
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".html", ".htm") + IMAGE_EXTENSIONS

_A4 = fitz.Rect(0, 0, 595, 842)
_FONT_SIZE = 11
_MAX_DOCX_UNPACKED_BYTES = 300 * 1024 * 1024


class UnsupportedDocumentError(ValueError):
    """The file cannot be read. The message is written for the person who uploaded it."""


def check_supported(filename: str, data: bytes) -> str:
    """Return the file's extension, or raise if its type or contents are not usable."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"{ext or 'This file type'} isn't supported. Use PDF, Word (.docx), Markdown, HTML, text, PNG, or JPG."
        )
    if not data.strip():
        raise UnsupportedDocumentError("This file is empty.")
    if ext == ".pdf" and b"%PDF-" not in data[:1024]:
        raise UnsupportedDocumentError("This file is named .pdf but isn't a PDF.")
    if ext == ".docx" and not zipfile.is_zipfile(io.BytesIO(data)):
        raise UnsupportedDocumentError("This file is named .docx but isn't a Word document.")
    if ext in IMAGE_EXTENSIONS and not data.startswith((b"\x89PNG", b"\xff\xd8\xff")):
        raise UnsupportedDocumentError(f"This file is named {ext} but isn't a PNG or JPG image.")
    return ext


def write_pdf(source: Path, target: Path, source_id: str) -> None:
    """Convert a supported non-PDF file to a PDF at ``target``.

    ``source_id`` is stored in the PDF so that two different uploads with the same text
    never produce identical bytes, and so never share a document ID in the pipeline.
    """
    data = source.read_bytes()
    ext = source.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        _image_to_pdf(data, target, source.stem, source_id)
        return
    if ext == ".docx":
        content, filetype = _docx_to_html(data), "html"
    elif ext == ".txt":
        content, filetype = _text_to_html(_decode(data)), "html"
    elif ext == ".md":
        content, filetype = _decode(data), "md"
    else:
        content, filetype = _decode(data), "html"

    with fitz.open(stream=content.encode("utf-8"), filetype=filetype) as flow:
        flow.layout(rect=_A4, fontsize=_FONT_SIZE)
        pdf_bytes = flow.convert_to_pdf()
    with fitz.open("pdf", pdf_bytes) as pdf:
        pdf.set_metadata({"title": source.stem, "keywords": source_id})
        pdf.save(str(target), garbage=3, deflate=True)


def _image_to_pdf(data: bytes, target: Path, title: str, source_id: str) -> None:
    """Place an image on an A4 page, turned to fit its shape."""
    try:
        picture = fitz.Pixmap(data)
    except Exception as exc:
        raise UnsupportedDocumentError("This image is damaged and can't be opened.") from exc
    width, height = (_A4.height, _A4.width) if picture.width > picture.height else (_A4.width, _A4.height)
    with fitz.open() as pdf:
        page = pdf.new_page(width=width, height=height)
        page.insert_image(page.rect + (20, 20, -20, -20), stream=data)
        pdf.set_metadata({"title": title, "keywords": source_id})
        pdf.save(str(target), garbage=3, deflate=True)


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _text_to_html(text: str) -> str:
    paragraphs = [p for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    body = "".join(f"<p>{html.escape(p.strip()).replace(chr(10), '<br/>')}</p>" for p in paragraphs)
    return f"<html><body>{body}</body></html>"


def _docx_to_html(data: bytes) -> str:
    from docx import Document
    from docx.table import Table

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(item.file_size for item in archive.infolist()) > _MAX_DOCX_UNPACKED_BYTES:
            raise UnsupportedDocumentError("This Word document is too large to open.")
    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:
        raise UnsupportedDocumentError("This Word document is damaged and can't be opened.") from exc

    parts = []
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            rows = "".join(
                "<tr>" + "".join(f"<td>{html.escape(cell.text)}</td>" for cell in row.cells) + "</tr>"
                for row in block.rows
            )
            parts.append(f"<table>{rows}</table>")
        elif block.text.strip():
            style = (block.style.name or "") if block.style is not None else ""
            level = style.removeprefix("Heading ")
            tag = f"h{min(int(level), 6)}" if style.startswith("Heading ") and level.isdigit() else "p"
            parts.append(f"<{tag}>{html.escape(block.text)}</{tag}>")
        if not isinstance(block, Table):
            parts += [_docx_image(document, blip) for blip in block._p.xpath(".//a:blip/@r:embed")]
    return f"<html><body>{''.join(parts)}</body></html>"


def _docx_image(document, relationship_id: str) -> str:
    """Embed a Word picture. Formats a PDF page can't show, such as EMF, are left out."""
    part = document.part.related_parts.get(relationship_id)
    if part is None or part.content_type not in ("image/png", "image/jpeg"):
        return ""
    data = base64.b64encode(part.blob).decode()
    return f'<p><img src="data:{part.content_type};base64,{data}"/></p>'
