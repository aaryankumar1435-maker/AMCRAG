"""Turns scanned pages and figures into text, so they can be searched and answered from.

Two tools with different strengths:
  - RapidOCR reads the words in an image. It runs in this process, on the CPU.
  - A small vision model in Ollama describes what a figure shows: which way the arrows
    point, how the bars compare. It is optional; without it, only the words are read.
"""

import base64
import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import httpx

try:
    import pymupdf as fitz
except ImportError:
    import fitz

from app.chunking.text_chunker import format_citation
from app.config import Settings, default_settings
from app.schemas.chunk import ChunkMetadata, DocumentChunk
from app.schemas.document import DocumentExtractionResult, PageExtraction

logger = logging.getLogger(__name__)

MIN_SIDE = 70  # Points. Smaller images are icons, logos, and bullets.
MIN_PAGE_SHARE = 0.03
FULL_PAGE_SHARE = 0.85
MIN_OCR_CONFIDENCE = 0.6
RENDER_DPI = 200
OCR_IMAGE_SIDE = 2400  # Pixels. Small print needs the detail.
VISION_IMAGE_SIDE = 1120  # Pixels. Larger images are much slower and overflow the model's context.
# A scanned page with more text than this is a page of writing, not a picture to describe.
MOSTLY_TEXT_CHARS = 600

CAPTION = re.compile(r"^\s*(fig(ure)?\.?|chart|diagram|graph|table|image)\s*\d+", re.IGNORECASE)

ARROWS_PROMPT = "Does this image contain boxes or labels that are connected by arrows? Answer only yes or no."

DESCRIBE_PROMPT = """Describe this figure from a document so that someone who can't see it can answer questions about it.

- Say what kind of figure it is and what it is about.
- Chart: give the axes and the units, then every value you can read.
- Photo, drawing, or slide: say what it shows, and repeat its text.

Only state what is visible. Do not guess unreadable values, and do not explain or interpret.
Write plain sentences in English, without headings."""

DIAGRAM_PROMPT = """Describe this diagram from a document so that someone who can't see it can answer questions about it.

- Say what kind of diagram it is and what it is about.
- Go through the arrows one by one. Write every arrow on its own line in exactly this form: A leads to B.

Only state what is visible, and do not explain or interpret.
Write plain sentences in English, without headings."""


class VisionUnavailableError(RuntimeError):
    """The vision model can't be used right now."""


@dataclass
class ImageReadResult:
    chunks: List[DocumentChunk] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class ImageReader:
    """Reads the images in a PDF that has already been through text extraction."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[httpx.Client] = None,
        ocr: Optional[Callable[[bytes], str]] = None,
    ):
        self.settings = settings or default_settings
        self._client = client or httpx.Client(
            base_url=(self.settings.vision_url or self.settings.llm_url).rstrip("/"),
            headers={"Authorization": f"Bearer {self.settings.llm_api_key}"} if self.settings.llm_api_key else {},
            timeout=httpx.Timeout(180.0, connect=5.0),
        )
        self._ocr = ocr or self._rapidocr
        self._ocr_engine = None
        self._recognized: Dict[str, str] = {}  # Words by image, for the document being read

    # ------------------------------------------------------------------ public

    def read(
        self,
        pdf_path: Path,
        extraction: DocumentExtractionResult,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> ImageReadResult:
        """Read scanned pages into ``extraction`` and return one or more chunks per figure."""
        result = ImageReadResult()
        report = on_progress or (lambda _: None)
        self._recognized = {}
        with fitz.open(pdf_path) as pdf:
            figures = self._find_figures(pdf, extraction)
            self._read_scanned_pages(pdf, extraction, figures, report, result)
            self._read_figures(pdf, extraction, figures, report, result)
        return result

    def close(self) -> None:
        self._client.close()

    @staticmethod
    def figure(pdf_path: Path, page: int, area: List[float]) -> bytes:
        """Return a figure as a PNG, sized for the vision model."""
        with fitz.open(pdf_path) as pdf:
            sheet = pdf[page - 1]
            return _render(sheet, fitz.Rect(area) & sheet.rect, VISION_IMAGE_SIDE)

    # ------------------------------------------------------------------ finding images

    def _find_figures(self, pdf, extraction: DocumentExtractionResult) -> Dict[int, list]:
        """Return the areas of each page that hold a figure."""
        seen_on: Dict[bytes, set] = {}
        placed: Dict[int, list] = {}
        for page in extraction.pages:
            infos = pdf[page.page_number - 1].get_image_info(hashes=True)
            placed[page.page_number] = infos
            for info in infos:
                seen_on.setdefault(info["digest"], set()).add(page.page_number)

        figures = {}
        for page in extraction.pages:
            sheet = pdf[page.page_number - 1]
            # An image repeated across pages is a letterhead or a background.
            areas = [
                fitz.Rect(info["bbox"]) & sheet.rect
                for info in placed[page.page_number]
                if len(seen_on[info["digest"]]) < 3
            ]
            areas += self._drawn_figures(sheet, page)
            figures[page.page_number] = [a for a in _merge(areas) if self._is_figure(a, sheet, page)]
        return figures

    @staticmethod
    def _drawn_figures(sheet, page: PageExtraction) -> list:
        """Find charts and diagrams drawn with lines and shapes instead of stored as an image."""
        # Fewer shapes than this is underlining, a border, or a shaded box.
        drawings = sheet.get_drawings()
        if len(drawings) < 8:
            return []
        tables = [fitz.Rect(t.bbox) for t in sheet.find_tables().tables] if page.tables else []
        areas = []
        for area in sheet.cluster_drawings(drawings=drawings, x_tolerance=20, y_tolerance=20):
            in_table = any(abs(area & t) > 0.6 * abs(area) for t in tables)
            shapes = sum(1 for d in drawings if d["rect"].intersects(area))
            if not in_table and shapes >= 8:
                areas.append(area + (-12, -12, 12, 12) & sheet.rect)  # Take in the labels at the edges
        return areas

    @staticmethod
    def _is_figure(area, sheet, page: PageExtraction) -> bool:
        if area.is_empty or area.width < MIN_SIDE or area.height < MIN_SIDE:
            return False
        share = abs(area) / abs(sheet.rect)
        # A scan that already has a text layer, or a page background: the text is there.
        if share > FULL_PAGE_SHARE and not page.ocr_needed:
            return False
        return share >= MIN_PAGE_SHARE

    # ------------------------------------------------------------------ reading images

    def _read_scanned_pages(self, pdf, extraction, figures, report, result: ImageReadResult) -> None:
        scanned = [p for p in extraction.pages if p.ocr_needed and (p.has_images or figures[p.page_number])]
        for position, page in enumerate(scanned, start=1):
            report(f"Reading scanned page {position} of {len(scanned)}")
            sheet = pdf[page.page_number - 1]
            text = self._words(_render(sheet, sheet.rect, OCR_IMAGE_SIDE))
            if len(text) >= MOSTLY_TEXT_CHARS:
                page.text, page.char_count = text, len(text)
                page.is_empty = page.ocr_needed = False
                page.from_image = True
                # The scan itself is one big image. Keep any separate figures on the page.
                figures[page.page_number] = [
                    a for a in figures[page.page_number] if abs(a) < FULL_PAGE_SHARE * abs(sheet.rect)
                ]
            else:
                figures[page.page_number] = [sheet.rect]
        for page in extraction.pages:
            if page.is_empty and not page.has_images and not figures[page.page_number]:
                page.ocr_needed = False  # Blank, not scanned

    def _read_figures(self, pdf, extraction, figures, report, result: ImageReadResult) -> None:
        todo = [(page, area) for page in extraction.pages for area in figures[page.page_number]]
        describe = bool(self.settings.vision_model)
        described: Dict[str, tuple] = {}
        unreadable = 0
        for position, (page, area) in enumerate(todo, start=1):
            report(f"Reading image {position} of {len(todo)}")
            sheet = pdf[page.page_number - 1]
            image = _render(sheet, area, OCR_IMAGE_SIDE)
            digest = hashlib.sha256(image).hexdigest()
            if digest not in described:
                words, description = self._words(image), ""
                if describe and len(words) < 3 * MOSTLY_TEXT_CHARS and position <= self.settings.vision_max_images:
                    try:
                        description = self._describe(_render(sheet, area, VISION_IMAGE_SIDE), words)
                    except VisionUnavailableError as exc:
                        logger.warning("Images in %s are read without descriptions: %s", pdf.name, exc)
                        result.warnings.append(
                            "Only the words in this document's images could be read, because the vision model isn't available."
                        )
                        describe = False
                described[digest] = (words, description)
            words, description = described[digest]
            if not words and not description:
                unreadable += 1
                continue
            page.ocr_needed = False
            result.chunks += self._chunks(extraction, page, area, sheet, words, description, len(result.chunks))
        if describe and len(todo) > self.settings.vision_max_images:
            result.warnings.append(
                f"This document has {len(todo)} images. The first {self.settings.vision_max_images} were "
                "described; for the rest, only the words in them were read."
            )
        if unreadable:
            logger.info("%d images in %s held nothing readable", unreadable, pdf.name)
        extraction.ocr_needed = any(p.ocr_needed for p in extraction.pages)

    def _describe(self, image: bytes, words: str) -> str:
        # Asked about arrows in a figure without any, the model makes them up. So check first.
        arrows = self._ask_vision(image, ARROWS_PROMPT, max_tokens=3).lower().startswith("yes")
        prompt = DIAGRAM_PROMPT if arrows else DESCRIBE_PROMPT
        if words:
            # Alphabetical on purpose: given in reading order, the model takes the order of the
            # words for the order of the steps, and gets the arrows wrong.
            labels = sorted(set(re.split(r"\n|  ", words)))
            prompt += f"\n\nWords found in the figure, for correct spelling:\n{', '.join(labels)[:1200]}"
        return self._ask_vision(image, prompt, max_tokens=500)

    def _ask_vision(self, image: bytes, prompt: str, max_tokens: int) -> str:
        payload = {
            "model": self.settings.vision_model,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": max_tokens},
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(image).decode()]}],
        }
        try:
            response = self._client.post("/api/chat", json=payload)
            response.raise_for_status()
            return response.json()["message"]["content"].strip()
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise VisionUnavailableError(str(exc)) from exc

    def _words(self, image: bytes) -> str:
        """Recognize an image once: an uploaded picture is both a scanned page and a figure."""
        digest = hashlib.sha256(image).hexdigest()
        if digest not in self._recognized:
            self._recognized[digest] = self._ocr(image)
        return self._recognized[digest]

    def _rapidocr(self, image: bytes) -> str:
        if self._ocr_engine is None:
            from rapidocr import RapidOCR

            self._ocr_engine = RapidOCR(params={"Global.log_level": "warning"})
        found = self._ocr_engine(image)
        if found.txts is None:
            return ""
        lines = [
            (box, text.strip())
            for box, text, score in zip(found.boxes, found.txts, found.scores)
            if score >= MIN_OCR_CONFIDENCE and text.strip()
        ]
        return _join_lines(lines)

    # ------------------------------------------------------------------ chunks

    def _chunks(self, extraction, page, area, sheet, words, description, start) -> List[DocumentChunk]:
        """Build searchable passages. The figure's caption is repeated in each of them."""
        meta = extraction.metadata
        heading = page.headings[0] if page.headings else None
        caption = _caption(sheet, area)
        title = f"Image on page {page.page_number}" + (f". {caption}" if caption else "") + "."
        parts = [description] if description else []
        parts += [f"Text in the image:\n{part}" for part in _split(words, self.settings.chunk_size)]
        if len(parts) == 2 and len(description) + len(words) <= 1.5 * self.settings.chunk_size:
            parts = ["\n".join(parts)]

        chunks = []
        for part in parts:
            text = f"{title}\n{part}"
            index = start + len(chunks)
            chunk_id = f"{meta.document_id}_i{index:04d}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=meta.document_id,
                    page_number=page.page_number,
                    text=text,
                    source_filename=meta.document_name,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    chunk_text=text,
                    metadata=ChunkMetadata(
                        document_id=meta.document_id,
                        document_name=meta.document_name,
                        source_filename=meta.document_name,
                        page_numbers=[page.page_number],
                        chunk_id=chunk_id,
                        chunk_index=index,
                        section=heading or "General",
                        section_heading=heading,
                        headings=[heading] if heading else [],
                        extraction_method="vision" if description else "ocr",
                        source_citation=format_citation(meta.document_name, [page.page_number]),
                        char_count=len(text),
                        token_estimate=max(1, len(text) // 4),
                        bbox=[round(v, 1) for v in area],
                        from_image=True,
                    ),
                )
            )
        return chunks


def _merge(areas: list) -> list:
    """Join overlapping areas, so a chart and the picture inside it are read once."""
    merged: list = []
    for area in sorted(areas, key=abs, reverse=True):
        if area.is_empty:
            continue
        for i, other in enumerate(merged):
            if abs(area & other) > 0.3 * abs(area):
                merged[i] = other | area
                break
        else:
            merged.append(area)
    return sorted(merged, key=lambda r: (r.y0, r.x0))


def _render(sheet, area, max_side: int) -> bytes:
    scale = min(RENDER_DPI / 72, max_side / max(area.width, area.height))
    return sheet.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=area, alpha=False).tobytes("png")


def _join_lines(lines: list) -> str:
    """Put recognized pieces of text back into rows, top to bottom and left to right."""
    columns = _columns(lines)
    if columns:
        return "\n".join(_join_lines(column) for column in columns)
    rows: list = []
    for box, text in sorted(lines, key=lambda line: min(p[1] for p in line[0])):
        top, bottom = min(p[1] for p in box), max(p[1] for p in box)
        left, middle = min(p[0] for p in box), (top + bottom) / 2
        if rows and rows[-1]["top"] <= middle <= rows[-1]["bottom"]:
            rows[-1]["cells"].append((left, text))
        else:
            rows.append({"top": top, "bottom": bottom, "cells": [(left, text)]})
    return "\n".join("  ".join(text for _, text in sorted(row["cells"])) for row in rows)


def _columns(lines: list) -> list:
    """Split a page of writing in two columns, which would otherwise be read straight across.

    Table cells and diagram labels also leave a gap in the middle, but they are short.
    """
    if len(lines) < 12:
        return []
    spans = [(min(p[0] for p in box), max(p[0] for p in box)) for box, _ in lines]
    left, right = min(s[0] for s in spans), max(s[1] for s in spans)
    middle, width = (left + right) / 2, right - left
    crossing = sum(1 for a, b in spans if a < middle < b)
    typical = sorted(b - a for a, b in spans)[len(spans) // 2]
    if crossing > 0.15 * len(lines) or typical < 0.3 * width:
        return []
    first = [line for line, (a, b) in zip(lines, spans) if a < middle]
    second = [line for line, (a, b) in zip(lines, spans) if a >= middle]
    return [first, second] if len(first) > 4 and len(second) > 4 else []


def _caption(sheet, area) -> str:
    """Find a line such as "Figure 3: ..." just above or below the figure."""
    nearby = fitz.Rect(area.x0 - 40, area.y0 - 45, area.x1 + 40, area.y1 + 45)
    for block in sheet.get_text("blocks", clip=nearby):
        text = " ".join(block[4].split())
        if CAPTION.match(text):
            return text[:300].rstrip(".")
    return ""


def _split(text: str, size: int) -> List[str]:
    parts, current = [], ""
    for line in text.splitlines():
        if current and len(current) + len(line) > size:
            parts.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    return parts + [current] if current else parts
