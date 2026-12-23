"""Reads a PDF page with its headings and tables.

Plain text extraction loses the layout: a table becomes loose words and a title looks like
any other line. Here, headings get "# " in front and every table row gets "| " in front,
with the column names repeated, so each row makes sense alone:
| Area: Chunking; Simple meaning: Splitting text; What can go wrong: ...
"""
import ctypes
import io
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass

import pdfplumber
import pypdfium2.raw as raw

log = logging.getLogger(__name__)
NUMBERED = re.compile(r"\d{1,2}(\.\d{1,2})*\.?\s+\S")
USUAL = re.compile(r"(abstract|introduction|conclusions?|references|acknowledge?ments?|appendix)", re.I)
LARGER = 1.12  # a heading is at least this much larger than normal text


@dataclass
class Line:
    text: str
    size: float  # typical letter height
    first: float  # height of the first letter
    bottom: float  # height of the line on the page


@dataclass
class Table:
    box: tuple[float, float, float, float]  # left, bottom, right, top
    rows: list[list[str]]
    page_height: float


def is_table(rows: list[list[str]]) -> bool:
    """Text boxes and forms are also drawn with lines. A real table has column names and filled cells."""
    if len(rows) < 2 or len(rows[0]) < 2:
        return False
    names, cells = rows[0], [cell for row in rows[1:] for cell in row]
    return all(names[1:]) and max(map(len, names)) <= 80 and sum(map(bool, cells)) >= len(cells) * 0.6


def find_tables(data: bytes, pages: list[int]) -> dict[int, list[Table]]:
    """Tables with drawn lines, per page index."""
    found: dict[int, list[Table]] = {}
    if not pages:
        return found
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for i in pages:
            page = pdf.pages[i]
            try:
                if page.rotation or tuple(page.bbox[:2]) != (0, 0):
                    continue  # positions would not match the text
                for table in page.find_tables():
                    rows = [[" ".join((cell or "").split()) for cell in row] for row in table.extract()]
                    left, top, right, bottom = table.bbox
                    height = float(page.height)
                    box = (left, height - bottom, right, height - top)
                    previous = found.get(i - 1, [None])[-1]
                    # A table that runs on from the bottom of the last page has no column names of its own.
                    if (previous and i not in found and len(previous.rows[0]) == len(rows[0]) and rows[0] != previous.rows[0]
                            and previous.box[1] < previous.page_height * 0.2 and box[3] > height * 0.8):
                        rows.insert(0, previous.rows[0])
                    if is_table(rows):
                        found.setdefault(i, []).append(Table(box, rows, height))
            except Exception as error:  # a strange drawing must not stop the whole file
                log.warning("Tables on page %s were read as normal text: %s", i + 1, error)
            finally:
                page.close()
    return found


def read_lines(textpage, tables: list[Table], rows_to_text) -> list[Line]:
    """The lines of a page in reading order. A table takes the place of its loose words."""
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    matrix, start_x, start_y = raw.FS_MATRIX(), ctypes.c_double(), ctypes.c_double()
    lines, letters, sizes, low, shown = [], [], [], 0.0, set()

    def finish():
        nonlocal letters, sizes
        text = "".join(letters)
        if text.strip():
            ordered = sorted(sizes) or [0.0]
            lines.append(Line(text, ordered[len(ordered) // 2], sizes[0] if sizes else 0.0, low))
        letters, sizes = [], []

    for i in range(textpage.count_chars()):
        code = raw.FPDFText_GetUnicode(textpage, i)
        if code in (10, 13):
            finish()
            continue
        letter = chr(code) if 0 < code < 0x110000 and not 0xD800 <= code < 0xE000 else ""
        if letter.strip():
            if tables and raw.FPDFText_GetCharBox(textpage, i, left, right, bottom, top):
                x, y = (left.value + right.value) / 2, (bottom.value + top.value) / 2
                inside = next((n for n, t in enumerate(tables) if t.box[0] <= x <= t.box[2] and t.box[1] <= y <= t.box[3]), None)
                if inside is not None:
                    if inside not in shown:
                        finish()
                        shown.add(inside)
                        for row in rows_to_text(tables[inside].rows).split("\n"):
                            lines.append(Line(f"| {row}", 0.0, 0.0, 0.0))
                    continue
            if letter.isalnum():
                # The size saved in the PDF. Measuring the drawn letter gives other results on Windows,
                # because it depends on the fonts of the computer.
                scale = math.hypot(matrix.b, matrix.d) if raw.FPDFText_GetMatrix(textpage, i, matrix) else 1.0
                sizes.append(round(raw.FPDFText_GetFontSize(textpage, i) * scale, 1))
                if raw.FPDFText_GetCharOrigin(textpage, i, start_x, start_y):
                    low = start_y.value
        letters.append(letter)
    finish()
    return lines


def mark_headings(pages: list[list[Line]]) -> list[str]:
    """Put "# " before headings. Larger letters give a higher level, as in "# Title" and "## Part"."""
    used = Counter()
    for lines in pages:
        for line in lines:
            used[line.size] += len(line.text) if line.size else 0
    body = used.most_common(1)[0][0] if used else 0.0

    def height(line: Line) -> float:
        """The letter height if this line is a heading, else 0."""
        text = line.text.strip()
        if not body or not line.size or not 3 <= len(text) <= 150 or sum(c.isalpha() for c in text) < 3:
            return 0.0
        if line.size >= body * LARGER:
            return line.size
        if USUAL.fullmatch(text):
            return max(line.first, body)
        if NUMBERED.match(text) and not text.endswith((".", ",", ";", ":")) and len(text) <= 90:
            if line.first >= body * LARGER:  # "1 INTRODUCTION" in small capitals
                return line.first
            if text.isupper():  # "3.1 METHOD" in the size of normal text
                return body
        return 0.0

    heights = [[height(line) for line in lines] for lines in pages]
    letters = sum(len(line.text) for lines in pages for line in lines)
    in_headings = sum(len(line.text) for lines, page in zip(pages, heights) for line, h in zip(lines, page) if h)
    if in_headings > letters * 0.4:
        return ["\n".join(line.text for line in lines) for lines in pages]  # a poster or slides: size says little
    levels = {h: min(n, 4) for n, h in enumerate(sorted({h for page in heights for h in page if h}, reverse=True), 1)}

    result = []
    for lines, page_heights in zip(pages, heights):
        out, last = [], (0.0, None)
        for line, h in zip(lines, page_heights):
            text = line.text.strip()
            before = last[1]
            if h and h == last[0] and before.bottom - line.bottom < h * 1.8 and not NUMBERED.match(text):
                out[-1] += " " + text  # a title on two lines
            else:
                out.append(f"{'#' * levels[h]} {text}" if h else line.text)
            last = (h, line)
        result.append("\n".join(out))
    # A single heading of the highest level is the title of the document. It is not a section,
    # and repeating it in every passage would make them all look alike to the search.
    top = re.findall(r"^# .+$", "\n".join(result), re.M)
    if len(top) == 1 and len(levels) > 1:
        result = [re.sub(r"^# ", "", page, flags=re.M) for page in result]
    return result


def carry_headings(pages: list[str]) -> list[str]:
    """Repeat the open headings at the top of the next page, so its text keeps its section."""
    result, open_headings = [], {}
    for page in pages:
        starts = re.match(r"\s*(#{1,6}) ", page)  # a page that starts with a heading only needs the ones above it
        above = [(level, title) for level, title in sorted(open_headings.items()) if not starts or level < len(starts[1])]
        result.append("\n".join([f"{'#' * level} {title}" for level, title in above] + [page]))
        for marks, title in re.findall(r"^(#{1,6}) (.+)$", page, re.M):
            open_headings = {level: t for level, t in open_headings.items() if level < len(marks)}
            open_headings[len(marks)] = title
    return result
