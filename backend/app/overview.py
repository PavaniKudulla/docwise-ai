"""Questions about a whole document, such as "What is this document about?".

No single passage holds that answer, so searching cannot find it. These questions are
answered from a summary of the whole document instead.
"""
import re
from pathlib import Path

from .chunking import split_sentences
from .retrieval import searchable, tokens

SECTION_CHARS = 150_000  # how much text the AI reads at once: about 60 pages
MAX_SECTIONS = 4  # longer documents are sampled evenly, to limit the number of AI calls

DOCS = r"(?:(?:this|these|the|my|that|those|all|uploaded|selected|whole|entire) )+(?:document|doc|file|pdf|report|paper|book|presentation)s?"
THIS = rf"(?:{DOCS}|this|these)"
CLEAR = re.compile("|".join((
    rf"what(?:'s| is| are| does| do) {THIS} (?:all |mainly |basically )?(?:about|cover|contain|talk about)",
    rf"(?:tell me |explain )?what {DOCS} (?:is|are) about",
    rf"(?:summari[sz]e|sum up)(?: {THIS})?|explain {DOCS}",
    rf"(?:give me |write |show me |i want |i need )?(?:an? |the )?(?:short |brief |quick )?(?:summary|overview|gist)(?: (?:of|for) {THIS})?",
    rf"what are the (?:main|key) (?:points|topics|ideas|themes)(?: (?:of|in) {THIS})?",
)))
POSSIBLE = re.compile(r"\b(?:about|summar\w*|overview|gist|topics?|documents?|pdf|whole|entire|(?:main|key) (?:points|ideas?|findings)|takeaways?|purpose|conclusions?|contributions?|tl;?dr)\b", re.I)
GENERAL_WORDS = set(tokens("document doc file pdf report paper book presentation"))


def is_overview(question: str) -> bool:
    """True when the wording is so clear that no AI is needed to decide."""
    text = " ".join(re.sub(r"[^\w\s']", " ", question.lower().replace("’", "'")).split())
    text = re.sub(r"^(?:(?:please|can you|could you|so|hey|hi|hello|ok|okay) )+|(?: please)+$", "", text)
    return CLEAR.fullmatch(text) is not None


def may_be_overview(question: str) -> bool:
    """True when it is worth asking the AI whether this is a question about a whole document."""
    return POSSIBLE.search(question) is not None


def named_documents(question: str, documents: list[dict]) -> list[dict]:
    """The documents whose file name is in the question. All of them when none is named."""
    asked = set(tokens(question)) - GENERAL_WORDS

    def named(document):
        words = set(tokens(re.sub(r"[_\W]+", " ", Path(document["name"]).stem))) - GENERAL_WORDS
        return bool(words) and words <= asked

    return [d for d in documents if named(d)] or documents


def sections(chunks: list[dict]) -> tuple[list[str], bool]:
    """Group the passages into large sections. Also tells whether some had to be left out."""
    groups, size = [[]], 0
    for text in (searchable(c) for c in chunks if c["text"]):
        if groups[-1] and size + len(text) > SECTION_CHARS:
            groups.append([])
            size = 0
        groups[-1].append(text)
        size += len(text)
    result = ["\n".join(group) for group in groups if group]
    if len(result) <= MAX_SECTIONS:
        return result, False
    step = (len(result) - 1) / (MAX_SECTIONS - 1)  # keeps the first and the last section
    return [result[round(i * step)] for i in range(MAX_SECTIONS)], True


def outline(chunks: list[dict]) -> str:
    """What can be said about a document without an AI: its headings, or else its first sentences."""
    headings = list(dict.fromkeys(c["heading"] for c in chunks if c["heading"]))
    if len(headings) > 1:
        more = f" and {len(headings) - 12} more" if len(headings) > 12 else ""
        return f"Sections: {', '.join(headings[:12])}{more}."
    first = next((c["text"] for c in chunks if c["text"]), "")
    return f"It begins: {' '.join(split_sentences(first)[:2])}" if first else "This file has no readable text."
