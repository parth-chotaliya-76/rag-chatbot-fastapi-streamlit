from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pdfplumber
import pytesseract
from bs4 import BeautifulSoup
from docx import Document
from pdf2image import convert_from_path
from PIL import Image
from pptx import Presentation


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".csv",
    ".xlsx",
    ".xls",
    ".html",
    ".htm",
    ".txt",
    ".md",
    ".json",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}


@dataclass
class LoadedPage:
    text: str
    page: str


def load_document(path: Path) -> list[LoadedPage]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix == ".pptx":
        return _load_pptx(path)
    if suffix in {".csv", ".xlsx", ".xls"}:
        return _load_table(path)
    if suffix in {".html", ".htm"}:
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
        for node in soup(["script", "style", "noscript"]):
            node.decompose()
        return [LoadedPage(soup.get_text("\n", strip=True), "Document")]
    if suffix in {".txt", ".md", ".json"}:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        return [LoadedPage(text, "Document")]
    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        with Image.open(path) as image:
            return [LoadedPage(pytesseract.image_to_string(image), "Image")]
    raise ValueError(f"Unsupported file type: {suffix}")


def _load_pdf(path: Path) -> list[LoadedPage]:
    pages: list[LoadedPage] = []
    with pdfplumber.open(path) as pdf:
        for index, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                images = convert_from_path(
                    str(path), first_page=index, last_page=index, dpi=200
                )
                if images:
                    text = pytesseract.image_to_string(images[0])
            if text.strip():
                pages.append(LoadedPage(text.strip(), f"Page {index}"))
    return pages


def _load_docx(path: Path) -> list[LoadedPage]:
    document = Document(path)
    sections = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            sections.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [LoadedPage("\n".join(sections), "Document")]


def _load_pptx(path: Path) -> list[LoadedPage]:
    presentation = Presentation(path)
    pages = []
    for index, slide in enumerate(presentation.slides, start=1):
        pieces: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text.strip():
                pieces.append(shape.text.strip())
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    pieces.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\n".join(pieces)
        if text:
            pages.append(LoadedPage(text, f"Slide {index}"))
    return pages


def _load_table(path: Path) -> list[LoadedPage]:
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        return [LoadedPage(frame.to_string(index=False), "CSV")]

    pages = []
    with pd.ExcelFile(path) as workbook:
        for sheet_name in workbook.sheet_names:
            frame = pd.read_excel(workbook, sheet_name=sheet_name, dtype=str).fillna("")
            text = frame.to_string(index=False)
            if text.strip():
                pages.append(LoadedPage(text, f"Sheet: {sheet_name}"))
    return pages
