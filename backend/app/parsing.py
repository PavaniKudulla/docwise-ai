"""Step 1 of RAG: turn any supported file into text segments and pictures."""
import csv
import io
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
from bs4 import BeautifulSoup
from docx import Document
from openpyxl import load_workbook
from PIL import Image, ImageOps
from pptx import Presentation

from .cleaning import clean_pdf_pages, clean_text
from .pdf_layout import carry_headings, find_tables, mark_headings, read_lines

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
MEDIA = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4", ".mov", ".mkv", ".webm"}
TEXT = {".txt", ".md"}
SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".html", ".htm"} | IMAGES | MEDIA | TEXT
MIN_PICTURE = 150  # pixels; smaller pictures are usually icons


class UnreadableFile(ValueError):
    """The message is safe to show to the user."""


@dataclass
class Segment:
    text: str = ""
    place: str = ""  # "Page 3", "Slide 2", "Sheet Prices" or "1:24"
    picture: Image.Image | None = None  # its text is read later with OCR


def read_file(filename: str, data: bytes, transcribe=None) -> list[Segment]:
    kind = Path(filename).suffix.lower()
    if kind not in SUPPORTED:
        raise UnreadableFile("This file type is not supported.")
    try:
        if kind == ".pdf":
            return read_pdf(data)
        if kind == ".docx":
            return read_word(data)
        if kind == ".pptx":
            return read_powerpoint(data)
        if kind == ".xlsx":
            return read_excel(data)
        if kind == ".csv":
            return [Segment(rows_to_text(csv.reader(io.StringIO(decode(data)))))]
        if kind in {".html", ".htm"}:
            return [Segment(html_to_text(decode(data)))]
        if kind in IMAGES:
            return [Segment(picture=open_picture(data))]
        if kind in TEXT:
            return [Segment(clean_text(decode(data)))]
    except Exception as error:
        raise UnreadableFile("This file could not be opened. It may be damaged or locked.") from error
    # Speech keeps its time, so an answer can point at the right moment.
    return [Segment(clean_text(text), f"{int(start) // 60}:{int(start) % 60:02d}") for start, text in transcribe(data)]


def decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def open_picture(data: bytes) -> Image.Image:
    picture = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    picture.thumbnail((2000, 2000))
    return picture


def read_pdf(data: bytes) -> list[Segment]:
    lines, pictures = [], []
    pdf = pdfium.PdfDocument(data)
    try:
        # Finding tables is slow, so only look on pages with drawn lines or boxes.
        drawn = [i for i, page in enumerate(pdf)
                 if len(list(page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_PATH], max_depth=3))) >= 3]
        tables = find_tables(data, drawn)
        for number, page in enumerate(pdf, 1):
            place = f"Page {number}"
            page_lines = read_lines(page.get_textpage(), tables.get(number - 1, []), rows_to_text)
            images = list(page.get_objects(filter=[pdfium_raw.FPDF_PAGEOBJ_IMAGE], max_depth=3))
            if sum(len(line.text) for line in page_lines) < 30 and images:
                # Almost no text but there is a picture: this is a scanned page.
                pictures.append(Segment(place=place, picture=page.render(scale=2).to_pil().convert("RGB")))
                page_lines = []
            else:
                for image in images:
                    if min(image.get_px_size()) >= MIN_PICTURE:
                        try:
                            pictures.append(Segment(place=place, picture=image.get_bitmap().to_pil().convert("RGB")))
                        except pdfium.PdfiumError:
                            continue
            lines.append(page_lines)
    finally:
        pdf.close()
    pages = carry_headings(clean_pdf_pages(mark_headings(lines)))
    return [Segment(text, f"Page {n}") for n, text in enumerate(pages, 1)] + pictures


def read_word(data: bytes) -> list[Segment]:
    doc = Document(io.BytesIO(data))
    lines = []
    for block in doc.iter_inner_content():  # paragraphs and tables in reading order
        if hasattr(block, "rows"):
            lines.append(rows_to_text([c.text for c in row.cells] for row in block.rows))
        else:
            heading = (block.style.name or "").startswith(("Heading", "Title"))
            lines.append(f"# {block.text}" if heading and block.text.strip() else block.text)
    return [Segment(clean_text("\n".join(lines)))] + pictures_in(doc.part)


def pictures_in(part, place: str = "") -> list[Segment]:
    found = []
    for relation in part.rels.values():
        if relation.is_external or "image" not in relation.reltype:
            continue
        try:
            picture = open_picture(relation.target_part.blob)
        except Exception:
            continue  # formats such as EMF drawings cannot be opened
        if min(picture.size) >= MIN_PICTURE:
            found.append(Segment(place=place, picture=picture))
    return found


def read_powerpoint(data: bytes) -> list[Segment]:
    segments = []
    for number, slide in enumerate(Presentation(io.BytesIO(data)).slides, 1):
        title = slide.shapes.title
        lines = [f"# {title.text_frame.text}"] if title is not None and title.text_frame.text.strip() else []
        for shape in slide.shapes:
            if shape.has_text_frame and (title is None or shape.shape_id != title.shape_id):
                lines.append(shape.text_frame.text)
            elif shape.has_table:
                lines.append(rows_to_text([c.text for c in row.cells] for row in shape.table.rows))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            lines.append(slide.notes_slide.notes_text_frame.text)
        place = f"Slide {number}"
        segments += [Segment(clean_text("\n".join(lines)), place), *pictures_in(slide.part, place)]
    return segments


def read_excel(data: bytes) -> list[Segment]:
    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    return [Segment(rows_to_text(sheet.iter_rows(values_only=True)), f"Sheet {sheet.title}") for sheet in book.worksheets]


def rows_to_text(rows) -> str:
    """Repeat the column names in every row, so each row makes sense alone."""
    names, lines = None, []
    for row in rows:
        cells = [clean_text(str(cell)).replace("\n", " ") if cell is not None else "" for cell in row]
        if not any(cells):
            continue
        if names is None:
            names = cells
            continue
        pairs = [f"{names[i]}: {cell}" if i < len(names) and names[i] else cell for i, cell in enumerate(cells) if cell]
        lines.append("; ".join(pairs).rstrip(".") + ".")
    return "\n".join(lines) or "; ".join(c for c in names or [] if c)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "svg"]):
        tag.decompose()
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.replace_with(f"\n# {tag.get_text(' ', strip=True)}\n")
    for tag in soup.find_all(["p", "li", "tr", "br", "div"]):
        tag.append("\n")
    for tag in soup.find_all(["td", "th"]):
        tag.append(" ")
    return clean_text(soup.get_text())
