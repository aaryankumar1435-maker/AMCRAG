"""Tests for reading scanned pages and figures. The OCR engine and vision model are faked."""

import base64
import io
import json

import httpx
import pytest
from docx import Document

from app.config import Settings
from app.extractors.pymupdf_extractor import PyMuPDFExtractor
from app.services.document_converter import fitz, write_pdf
from app.services.image_reader import ARROWS_PROMPT, ImageReader, _join_lines
from app.services.pipeline import DocumentProcessingPipeline

PROSE = "The annual report covers sales in every region and explains the main changes since last year. " * 3
DESCRIPTION = "Source code leads to the compiler. The compiler leads to bytecode."


def picture(width=400, height=300, shade=200):
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, width, height), False)
    pixmap.clear_with(shade)
    return pixmap.tobytes("png")


class FakeVision:
    def __init__(self, up=True, arrows=False):
        self.up, self.arrows, self.requests = up, arrows, []

    def __call__(self, request):
        if not self.up:
            raise httpx.ConnectError("refused")
        body = json.loads(request.content)
        if body["messages"][0]["content"] == ARROWS_PROMPT:
            return httpx.Response(200, json={"message": {"content": "Yes." if self.arrows else "No."}})
        self.requests.append(body)
        return httpx.Response(200, json={"message": {"content": DESCRIPTION}})


@pytest.fixture
def read(tmp_path):
    def run(build, words="Compiler  Bytecode", vision=None, **overrides):
        vision = vision or FakeVision()
        path = tmp_path / "file.pdf"
        with fitz.open() as pdf:
            build(pdf)
            pdf.save(path)
        settings = Settings(_env_file=None, base_dir=tmp_path, render_dpi=72, prefer_docling=False, **overrides)
        client = httpx.Client(transport=httpx.MockTransport(vision), base_url="http://ollama")
        reader = ImageReader(settings, client, ocr=lambda _: words)
        pipeline = DocumentProcessingPipeline(settings, PyMuPDFExtractor(settings), image_reader=reader)
        return pipeline.process_file(path), vision

    return run


def add_page(pdf, text="", image=None, area=(100, 300, 400, 500)):
    page = pdf.new_page()
    if text:
        page.insert_textbox(fitz.Rect(50, 50, 550, 280), text, fontsize=11)
    if image:
        page.insert_image(fitz.Rect(area), stream=image)
    return page


def from_images(output):
    return [c for c in output.chunks if c.metadata.get("from_image")]


def test_figure_becomes_a_passage_with_its_caption_and_page(read):
    def build(pdf):
        add_page(pdf, PROSE)
        page = add_page(pdf, PROSE, picture())
        page.insert_text((110, 520), "Figure 2: How Java code is compiled")

    output, vision = read(build)
    (chunk,) = from_images(output)
    assert chunk.page_number == 2
    for expected in ("Figure 2: How Java code is compiled", DESCRIPTION, "Compiler  Bytecode"):
        assert expected in chunk.text
    assert len(output.chunks) > 1, "the page's own text is still there"
    request = vision.requests[0]["messages"][0]
    assert base64.b64decode(request["images"][0]).startswith(b"\x89PNG")
    assert "Compiler" in request["content"]


def test_scanned_page_of_writing_is_read_as_text_not_described(read):
    def build(pdf):
        add_page(pdf, image=picture(600, 800), area=(0, 0, 595, 842))

    output, vision = read(build, words="The lease ends on 4 May 2031.\n" * 40)
    assert output.chunks and all("4 May 2031" in c.text for c in output.chunks)
    assert len(from_images(output)) == len(output.chunks)
    assert not output.ocr_needed and output.status == "success"
    assert vision.requests == []


def test_logos_and_repeated_letterheads_are_skipped(read):
    def build(pdf):
        for shade in (10, 20, 30):
            page = add_page(pdf, PROSE, picture(shade=99))
            page.insert_image(fitz.Rect(500, 20, 540, 60), stream=picture(40, 40, shade))

    output, vision = read(build)
    assert from_images(output) == [] and vision.requests == []


def test_searchable_scan_is_not_read_twice(read):
    def build(pdf):
        page = add_page(pdf, image=picture(600, 800), area=(0, 0, 595, 842))
        page.insert_textbox(fitz.Rect(50, 50, 550, 280), PROSE, fontsize=11)

    output, vision = read(build)
    assert from_images(output) == [] and vision.requests == []


def test_chart_drawn_with_shapes_is_found(read):
    def build(pdf):
        page = add_page(pdf, PROSE)
        for i in range(10):
            page.draw_rect(fitz.Rect(120 + 28 * i, 480 - 15 * i, 140 + 28 * i, 500), fill=(0, 0, 1))

    output, _ = read(build)
    assert len(from_images(output)) == 1


def test_words_are_kept_when_the_vision_model_is_down(read):
    output, _ = read(lambda pdf: add_page(pdf, PROSE, picture()), vision=FakeVision(up=False))
    (chunk,) = from_images(output)
    assert "Compiler  Bytecode" in chunk.text and DESCRIPTION not in chunk.text
    assert any(w.startswith("Only the words in") for w in output.warnings)


def test_description_limit_is_reported(read):
    def build(pdf):
        for shade in (10, 20, 30):
            add_page(pdf, PROSE, picture(shade=shade))

    output, vision = read(build, vision_max_images=1)
    assert len(vision.requests) == 1 and len(from_images(output)) == 3
    assert any("has 3 images" in w for w in output.warnings)


def test_arrows_are_only_asked_for_when_there_are_some(read):
    for arrows in (True, False):
        _, vision = read(lambda pdf: add_page(pdf, PROSE, picture()), vision=FakeVision(arrows=arrows))
        assert ("leads to" in vision.requests[0]["messages"][0]["content"]) is arrows


def test_same_figure_twice_is_described_once(read):
    def build(pdf):
        add_page(pdf, PROSE, picture())
        add_page(pdf, PROSE, picture())

    output, vision = read(build)
    assert len(vision.requests) == 1
    assert {c.page_number for c in from_images(output)} == {1, 2}


def test_a_page_that_is_one_picture_is_recognized_once(tmp_path):
    path, calls = tmp_path / "file.pdf", []
    with fitz.open() as pdf:
        add_page(pdf, image=picture(600, 800), area=(0, 0, 595, 842))
        pdf.save(path)
    settings = Settings(_env_file=None, base_dir=tmp_path, render_dpi=72, prefer_docling=False, vision_model="")
    reader = ImageReader(settings, ocr=lambda image: calls.append(image) or "Exit on the left")
    output = DocumentProcessingPipeline(settings, PyMuPDFExtractor(settings), image_reader=reader).process_file(path)
    assert "Exit on the left" in from_images(output)[0].text
    assert len(calls) == 1


def test_a_crash_while_reading_images_keeps_the_text(tmp_path):
    class Broken:
        def read(self, *_):
            raise RuntimeError("boom")

    path = tmp_path / "file.pdf"
    with fitz.open() as pdf:
        add_page(pdf, PROSE)
        pdf.save(path)
    settings = Settings(_env_file=None, base_dir=tmp_path, render_dpi=72, prefer_docling=False)
    output = DocumentProcessingPipeline(settings, image_reader=Broken()).process_file(path)
    assert output.chunks
    assert output.warnings == ["The images in this document couldn't be read."]


def box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_recognized_lines_are_put_in_reading_order():
    table = [(box(200, 12, 240, 22), "12%"), (box(0, 10, 60, 20), "North"), (box(0, 40, 60, 50), "South")]
    assert _join_lines(table) == "North  12%\nSouth"

    columns = [
        (box(x, 20 * i, x + 200, 20 * i + 12), f"{side}{i}") for i in range(8) for x, side in ((0, "L"), (240, "R"))
    ]
    assert _join_lines(columns).split() == [f"L{i}" for i in range(8)] + [f"R{i}" for i in range(8)]


def test_word_pictures_and_image_files_become_pages(tmp_path):
    word = Document()
    word.add_paragraph("Before the picture.")
    word.add_picture(io.BytesIO(picture()))
    word.save(tmp_path / "a.docx")
    (tmp_path / "b.png").write_bytes(picture())
    for name in ("a.docx", "b.png"):
        write_pdf(tmp_path / name, tmp_path / "out.pdf", "id")
        with fitz.open(tmp_path / "out.pdf") as pdf:
            assert len(pdf[0].get_image_info()) == 1, name
