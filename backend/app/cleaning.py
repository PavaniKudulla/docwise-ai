"""Step 2 of RAG: remove noise, because bad text in means bad answers out."""
import re
import unicodedata
from collections import Counter


def clean_text(text: str) -> str:
    """Safe fixes for every file type."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Words cut at the end of a line: "transpor-\ntation" becomes "transportation".
    text = re.sub(r"(?<=\w)[-\u00ad\u2010\ufffe\x02]\s*\n\s*(?=[a-z])", "", text)
    text = unicodedata.normalize("NFKC", text)  # joined letters such as "ﬁ" become "fi"
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\u00ad\u200b-\u200f\ufeff\ufffe]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r" ?\n ?", "\n", text).strip()


def _fingerprint(line: str) -> str:
    """Make "Report | Page 3" and "Report | Page 4" look the same.

    Full sentences keep their numbers, so real facts are never mistaken for a footer.
    """
    line = line.strip().lower()
    return line if len(line) > 60 or line.endswith((".", "!", "?", ";", ":")) else re.sub(r"\d+", "#", line)


def remove_headers_and_footers(pages: list[str], edge: int = 2) -> list[str]:
    """Drop lines that repeat at the top or bottom of most pages, and page numbers."""
    split = [[line for line in page.split("\n") if line.strip()] for page in pages]
    seen = Counter()
    for lines in split:
        seen.update({_fingerprint(line) for line in lines[:edge] + lines[-edge:]})
    repeated = {f for f, n in seen.items() if len(pages) >= 3 and n >= max(3, len(pages) * 0.5)}
    page_number = re.compile(r"(page )?\d{1,4}( (of|/) \d{1,4})?", re.I)

    result = []
    for lines in split:
        last = len(lines) - edge
        result.append("\n".join(
            line for i, line in enumerate(lines)
            if not ((i < edge or i >= last)
                    and (_fingerprint(line) in repeated or page_number.fullmatch(line.strip())))
        ))
    return result


def join_wrapped_lines(page: str) -> str:
    """PDFs break lines at the paper's edge. Join those lines back into sentences."""
    lines = page.split("\n")
    # Headings and table rows are marked by pdf_layout.py. They are never part of a sentence.
    marked = ("#", "| ")
    widest = max((len(line) for line in lines if not line.startswith(marked)), default=0)
    out: list[str] = []
    previous = ""
    for line in lines:
        starts_item = re.match(r"([•●▪*-]|\d+[.)])\s", line)
        wrapped = previous and not line.startswith(marked) and not previous.startswith(marked) and not starts_item and not re.search(r"[.!?:]$", previous) and (
            line[:1].islower() or len(previous) > widest * 0.6
        )
        if wrapped:
            out[-1] += " " + line
        else:
            out.append(line)
        previous = line
    return "\n".join(out)


def finish_sentences(pages: list[str]) -> list[str]:
    """When a sentence runs onto the next page, bring its end back, so it is not cut in half."""
    pages = list(pages)
    for i in range(len(pages) - 1):
        ending = re.match(r"[^\n]{1,500}?[.!?](?=\s|$)", pages[i + 1])
        if ending and re.search(r"[\w,;]$", pages[i]) and ending[0][0].isalnum():
            # Only when the last line looks like running text and not like a title.
            last = pages[i].rsplit("\n", 1)[-1]
            if len(last) > 40 and not last.startswith(("#", "| ")):
                pages[i] += " " + ending[0]
                pages[i + 1] = pages[i + 1][ending.end():].lstrip()
    return pages


def clean_pdf_pages(pages: list[str]) -> list[str]:
    pages = remove_headers_and_footers([clean_text(p) for p in pages])
    pages = finish_sentences([join_wrapped_lines(p) for p in pages])
    return [re.sub(r"^\| ", "", p, flags=re.M) for p in pages]
